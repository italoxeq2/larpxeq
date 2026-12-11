//! Instructions of the console's processor that the host's may lack, done in
//! software.
//!
//! The title was compiled for the console's processor (Zen 2) and uses some
//! of its instructions that other processors do not have: `clzero`, `rdpru`,
//! `monitorx` and `mwaitx`, SSE4a's `extrq` and `insertq`, and `rdpid` and
//! `clwb`, which older processors lack. On a host without one, the
//! instruction raises an illegal-instruction exception; [`emulate`], called
//! by the crate's vectored handler on the faulting thread, does its work on
//! the thread's context and steps over it. Everything else is left to the
//! caller (`ud2`, the title's own trap, among it).
//!
//! The handler runs very often: the title zeroes memory with a `clzero` loop
//! all through a frame, one exception per 64-byte line. So that loop is
//! recognised and done whole in one exception, and Windows is asked as little
//! as possible. Whether memory may be written is asked once per region and
//! remembered per thread ([`Regions`]): a `VirtualQuery` walks the pages of
//! the region it answers for and takes milliseconds in the title's large
//! heaps. Whether the page after the faulting instruction's may be read, once
//! per instruction address ([`Answers`]). Nothing on the path of every
//! exception allocates or blocks.
//!
//! The decoding, the bit-field arithmetic and the loop's arithmetic touch no
//! Windows interface; the rest is compiled for Windows only.
//!
//! `LARP_SSE4A_PATCH=1` ([`sse4a_patch`]): an `extrq` or `insertq` with
//! immediates is replaced at its first fault by a jump to the same work in
//! plain x86-64, so that it faults no more.

use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, OpKind, Register};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache, M128A};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOMBINE, PAGE_WRITECOPY, VirtualAlloc, VirtualProtect, VirtualQuery,
};
#[cfg(windows)]
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessorNumber};

/// The host's page size: the faulting instruction's page is readable, the
/// next one need not be.
const PAGE: u64 = 0x1000;
/// The line `clzero` zeroes.
const LINE: u64 = 64;
/// The bytes decoded at `Rip`: the zeroing loop's four instructions at their
/// longest (15 bytes each).
const WINDOW: usize = 64;
/// The most bytes one exception zeroes in a loop; the loop resumes with the
/// next exception.
const ZERO_BUDGET: u64 = 1 << 30;
/// The answers a remembered region gives before it is forgotten, so that a
/// region freed or protected meanwhile does not stay writable for long.
const REGION_USES: u32 = 4096;
/// The lengths a `clwb` with a memory operand can have.
const CLWB_LEN: std::ops::RangeInclusive<u64> = 4..=15;
/// The bytes left in the faulting instruction's page from which the caller
/// tells a `clwb` (it reads no further than the page).
const CALLER_READS: u64 = 15;
/// The emulated count from which every power of two is reported.
const REPORT_FROM: u64 = 1 << 16;

/// The arithmetic flags in RFLAGS.
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;
const ARITHMETIC: u32 = CF | PF | AF | ZF | SF | OF;

/// The instructions handled, by what they do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `clzero`; with an address-size prefix the address is EAX.
    Clzero {
        addr32: bool,
    },
    /// The title's zeroing loop at `Rip`: `clzero` (64-bit address), `add rax,
    /// 40h`, `cmp rax, limit`, `jb` back to the `clzero`. `limit` is a general
    /// register's number.
    ZeroLoop {
        limit: usize,
    },
    /// The title's other zeroing loop, faulting at its `clzero`: `mov rax,
    /// ptr` at `start`, `add ptr, 40h`, `clzero` (64-bit address), `cmp ptr,
    /// limit`, `jb` back to `start`. `ptr` and `limit` are general
    /// registers' numbers; `after` is the address after the `clzero`.
    /// Recognised from the `clzero` on ([`zero_loop`]); the two
    /// instructions before it are checked with `LARP_CLZERO_PTR_LOOP=1`
    /// ([`emulate`]), and without it the `clzero` is done alone.
    ZeroLoopPtr {
        ptr: usize,
        limit: usize,
        start: u64,
        after: u64,
    },
    Rdpru,
    /// `rdpid`, into the general register of this number.
    Rdpid {
        reg: usize,
    },
    Monitorx,
    Mwaitx,
    /// `clwb`. `plain`: encoded as the caller's own handling knows it (`66`,
    /// a REX prefix or none, `0F AE`).
    Clwb {
        plain: bool,
    },
    /// SSE4a `extrq` on XMM register `dst`.
    Extrq {
        dst: usize,
        field: Field,
    },
    /// SSE4a `insertq` of XMM register `src`'s low bits into `dst`.
    Insertq {
        dst: usize,
        src: usize,
        field: Field,
    },
    /// A short jump where an instruction faulted: another thread put it over
    /// a `clwb` ([`jump_over`]) after this one faulted on it, so the thread
    /// resumes at the same address. Only the jump that function writes
    /// counts: two bytes, to the end of an instruction a `clwb` can be. So
    /// does a `nop r/m32` or a `pause` there, which [`patch_wait`] put over a
    /// `monitorx` or `mwaitx`.
    Replaced,
    /// A `jmp rel32` to a stub of [`patch_sse4a`] where an instruction
    /// faulted: another thread put it over an `extrq` or `insertq` after this
    /// one faulted on it, so the thread resumes at the same address.
    Patched,
}

/// Where an `extrq` or `insertq` takes its field's length and index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    /// The two immediates, length first.
    Immediate { len: u8, index: u8 },
    /// The source register: its low quadword for `extrq`, its high one for
    /// `insertq` (see [`field_of`]).
    Register(usize),
}

impl Op {
    /// The name in the log, and the bit that says it was logged once.
    fn kind(self) -> (&'static str, u32) {
        match self {
            Op::Clzero { .. } => ("clzero", 1 << 0),
            Op::ZeroLoop { .. } => ("clzero loop", 1 << 1),
            Op::Rdpru => ("rdpru", 1 << 2),
            Op::Rdpid { .. } => ("rdpid", 1 << 3),
            Op::Monitorx => ("monitorx", 1 << 4),
            Op::Mwaitx => ("mwaitx", 1 << 5),
            Op::Clwb { .. } => ("clwb", 1 << 6),
            Op::Extrq { .. } => ("extrq", 1 << 7),
            Op::Insertq { .. } => ("insertq", 1 << 8),
            Op::Replaced => ("replaced in place", 1 << 9),
            Op::Patched => ("replaced extrq/insertq", 1 << 10),
            Op::ZeroLoopPtr { .. } => ("clzero pointer loop", 1 << 11),
        }
    }
}

/// [`Op::kind`]'s names by bit, for the counts in the report.
#[cfg(windows)]
const KIND_NAMES: [&str; KINDS] = [
    "clzero",
    "clzero loop",
    "rdpru",
    "rdpid",
    "monitorx",
    "mwaitx",
    "clwb",
    "extrq",
    "insertq",
    "replaced in place",
    "replaced extrq/insertq",
    "clzero pointer loop",
];
#[cfg(windows)]
const KINDS: usize = 12;

/// What the bytes at an address are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decoded {
    /// None: nothing of this module's.
    op: Option<Op>,
    /// The address after the instruction, or after the loop's `jb`.
    next: u64,
    /// The bytes ended before the answer was certain: the instruction at
    /// the address, or the loop that may follow a `clzero`, runs past them.
    short: bool,
}

/// What the bytes at `ip` are, decoded in 64-bit mode.
fn classify(bytes: &[u8], ip: u64) -> Decoded {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let ins = decoder.decode();
    let short = decoder.last_error() == DecoderError::NoMoreBytes;
    let next = ins.next_ip();
    let xmm = |i: u32| xmm_number(ins.op_register(i));
    let op = match ins.code() {
        Code::Clzeroq => match zero_loop(&mut decoder, ip) {
            Tail::Loop { limit, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoop { limit }),
                    next: end,
                    short: false,
                };
            }
            Tail::PtrLoop { ptr, limit, start, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoopPtr { ptr, limit, start, after: next }),
                    next: end,
                    short: false,
                };
            }
            Tail::Not => Some(Op::Clzero { addr32: false }),
            Tail::Short => {
                return Decoded {
                    op: Some(Op::Clzero { addr32: false }),
                    next,
                    short: true,
                };
            }
        },
        Code::Clzerod => Some(Op::Clzero { addr32: true }),
        Code::Rdpru => Some(Op::Rdpru),
        Code::Rdpid_r64 => gpr_number(ins.op0_register()).map(|reg| Op::Rdpid { reg }),
        Code::Monitorxq | Code::Monitorxd => Some(Op::Monitorx),
        Code::Mwaitx => Some(Op::Mwaitx),
        Code::Clwb_m8 if ins.op0_kind() == OpKind::Memory => Some(Op::Clwb {
            plain: matches!(
                bytes,
                [0x66, 0x0f, 0xae, ..] | [0x66, 0x40..=0x4f, 0x0f, 0xae, ..]
            ),
        }),
        Code::Extrq_xmm_imm8_imm8 => xmm(0).map(|dst| Op::Extrq {
            dst,
            field: Field::Immediate {
                len: ins.immediate8(),
                index: ins.immediate8_2nd(),
            },
        }),
        Code::Extrq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Extrq {
                dst,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm_imm8_imm8 => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Immediate {
                    len: ins.immediate8(),
                    index: ins.immediate8_2nd(),
                },
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Jmp_rel8_64
            if ins.len() == 2 && CLWB_LEN.contains(&ins.near_branch_target().wrapping_sub(ip)) =>
        {
            Some(Op::Replaced)
        }
        Code::Jmp_rel32_64 if ins.len() == 5 && in_stubs(ins.near_branch_target()) => {
            Some(Op::Patched)
        }
        // port-gellhorn: what [`patch_wait`] writes; neither faults unless locked.
        Code::Nop_rm32 | Code::Pause if !ins.has_lock_prefix() => Some(Op::Replaced),
        _ => None,
    };
    Decoded { op, next, short }
}

/// What follows a `clzero`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// The zeroing loop, with its limit register's number and the address
    /// after its `jb`.
    Loop {
        limit: usize,
        end: u64,
    },
    /// `cmp ptr, limit` and a `jb` to `start`, 7 to 10 bytes before the
    /// `clzero`: the end of the other zeroing loop ([`Op::ZeroLoopPtr`]),
    /// if the bytes from `start` are its head ([`ptr_loop_head`]).
    PtrLoop {
        ptr: usize,
        limit: usize,
        start: u64,
        end: u64,
    },
    Not,
    /// The bytes end before the loop could be told from other code.
    Short,
}

/// Whether the instructions after the `clzero` at `at` (the decoder is past
/// it) are the rest of the zeroing loop.
fn zero_loop(decoder: &mut Decoder<'_>, at: u64) -> Tail {
    // Each step decodes one instruction and checks it; the bytes running out
    // at any step leave the answer open.
    let mut next = || {
        let ins = decoder.decode();
        (decoder.last_error() != DecoderError::NoMoreBytes).then_some(ins)
    };
    let Some(add) = next() else {
        return Tail::Short;
    };
    let adds = matches!(
        add.code(),
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
    ) && add.op0_kind() == OpKind::Register
        && add.op0_register() == Register::RAX
        && add.try_immediate(1).is_ok_and(|v| v == LINE);
    if !adds {
        // The other loop: `cmp ptr, limit; jb start`, `start` the `mov rax,
        // ptr` (3 bytes) and `add ptr, 40h` (4 or 7) before the `clzero`.
        let cmp = add;
        let usable = |r: Register| r.is_gpr64() && r != Register::RAX && r != Register::RSP;
        let regs = match cmp.code() {
            Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
                if cmp.op0_kind() == OpKind::Register
                    && cmp.op1_kind() == OpKind::Register
                    && usable(cmp.op0_register())
                    && usable(cmp.op1_register())
                    && cmp.op0_register() != cmp.op1_register() =>
            {
                gpr_number(cmp.op0_register()).zip(gpr_number(cmp.op1_register()))
            }
            _ => None,
        };
        let Some((ptr, limit)) = regs else { return Tail::Not };
        let Some(jb) = next() else { return Tail::Short };
        let start = jb.near_branch_target();
        let back = at.wrapping_sub(start);
        return if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) && (7..=10).contains(&back) {
            Tail::PtrLoop { ptr, limit, start, end: jb.next_ip() }
        } else {
            Tail::Not
        };
    }
    let Some(cmp) = next() else {
        return Tail::Short;
    };
    let limit = match cmp.code() {
        Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
            if cmp.op0_kind() == OpKind::Register
                && cmp.op1_kind() == OpKind::Register
                && cmp.op0_register() == Register::RAX
                && cmp.op1_register() != Register::RAX =>
        {
            gpr_number(cmp.op1_register())
        }
        _ => None,
    };
    let Some(limit) = limit else { return Tail::Not };
    let Some(jb) = next() else { return Tail::Short };
    if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) && jb.near_branch_target() == at {
        Tail::Loop {
            limit,
            end: jb.next_ip(),
        }
    } else {
        Tail::Not
    }
}

/// Whether `head`, the bytes from `start` up to a `clzero`, are `mov rax,
/// ptr` and `add ptr, 40h` and nothing else: the head of
/// [`Op::ZeroLoopPtr`].
fn ptr_loop_head(head: &[u8], start: u64, ptr: usize) -> bool {
    let mut decoder = Decoder::with_ip(64, head, start, DecoderOptions::NONE);
    let mov = decoder.decode();
    let add = decoder.decode();
    let is_ptr = |r: Register| gpr_number(r) == Some(ptr);
    !mov.is_invalid()
        && !add.is_invalid()
        && decoder.position() == head.len()
        && matches!(mov.code(), Code::Mov_rm64_r64 | Code::Mov_r64_rm64)
        && mov.op0_kind() == OpKind::Register
        && mov.op1_kind() == OpKind::Register
        && mov.op0_register() == Register::RAX
        && is_ptr(mov.op1_register())
        && matches!(add.code(), Code::Add_rm64_imm8 | Code::Add_rm64_imm32)
        && add.op0_kind() == OpKind::Register
        && is_ptr(add.op0_register())
        && add.try_immediate(1).is_ok_and(|v| v == LINE)
}

/// A 64-bit general register's number in the encoding (RAX 0 to R15 15).
fn gpr_number(reg: Register) -> Option<usize> {
    reg.is_gpr64().then(|| reg.number())
}

/// An XMM register's number, for the 16 a context holds.
fn xmm_number(reg: Register) -> Option<usize> {
    (reg.is_xmm() && reg.number() < 16).then(|| reg.number())
}

/// The mask of a field of this length (six bits; 0 means 64).
fn field_mask(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// `extrq`: the field of `value` at `index`, moved down to bit 0 and
/// zero-extended. A field that runs past bit 63 gives the bits up to 63.
fn extrq(value: u64, len: u8, index: u8) -> u64 {
    (value >> (index & 63)) & field_mask(len)
}

/// `insertq`: `dst` with its field at `index` replaced by the low bits of
/// `src`. The bits of a field that would run past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u8, index: u8) -> u64 {
    let mask = field_mask(len);
    let at = index & 63;
    (dst & !(mask << at)) | ((src & mask) << at)
}

/// A field's length and index as a register holds them: bits 5:0 and 13:8
/// of the quadword (`extrq`'s source's low one, `insertq`'s source's high
/// one).
fn field_of(control: u64) -> (u8, u8) {
    ((control & 63) as u8, ((control >> 8) & 63) as u8)
}

/// The room [`patch_sse4a`] writes its stubs to, near the title's code.
const STUBS_LEN: u64 = 64 << 10;
/// [`STUBS`] when no room within reach of the title's code was had.
const NO_STUBS: u64 = 1;
/// Where the stubs' room starts: 0 before the first patch.
static STUBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether `at` lies in the stubs' room.
fn in_stubs(at: u64) -> bool {
    let base = STUBS.load(std::sync::atomic::Ordering::Acquire);
    base > NO_STUBS && (base..base + STUBS_LEN).contains(&at)
}

/// `jmp rel32` at `at` to `to`, if it reaches.
fn jump(at: u64, to: u64) -> Option<[u8; 5]> {
    let rel = i32::try_from(to.wrapping_sub(at.wrapping_add(5)) as i64).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// `movq r64, xmm` (`to_gpr`) or `movq xmm, r64`, the general register being
/// RAX, RCX or RDX (0 to 2). The second zeroes the XMM register's high
/// quadword, as [`apply`] does.
fn movq(xmm: usize, gpr: u8, to_gpr: bool) -> [u8; 5] {
    let xmm = xmm as u8;
    let rex = 0x48 | (((xmm >> 3) & 1) << 2);
    let op = if to_gpr { 0x7e } else { 0x6e };
    [0x66, rex, 0x0f, op, 0xc0 | ((xmm & 7) << 3) | gpr]
}

/// `extrq` or `insertq` with immediates as plain x86-64 at `stub`, which
/// jumps to `back` at its end: the destination's low quadword as [`extrq`]
/// and [`insertq`] give it, its high one zeroed (as [`apply`] leaves it),
/// every general register and the flags as they were. None for the forms
/// that take their field from a register.
///
/// From our ReVIctory-based engine (port-gellhorn, branch `up6`,
/// `victory-loader` `console_insn.rs` `sse4a_stub`), as foxhound PR #386 does.
fn sse4a_stub(op: Op, stub: u64, back: u64) -> Option<Vec<u8>> {
    let mov_rdx = |value: u64| {
        let mut bytes = vec![0x48, 0xba]; // mov rdx, imm64
        bytes.extend(value.to_le_bytes());
        bytes
    };
    let mut code = vec![0x9c, 0x50, 0x51, 0x52]; // pushfq; push rax; push rcx; push rdx
    match op {
        Op::Extrq {
            dst,
            field: Field::Immediate { len, index },
        } => {
            code.extend(movq(dst, 0, true)); // movq rax, dst
            code.extend([0x48, 0xc1, 0xe8, index & 63]); // shr rax, index
            code.extend(mov_rdx(field_mask(len)));
            code.extend([0x48, 0x21, 0xd0]); // and rax, rdx
            code.extend(movq(dst, 0, false)); // movq dst, rax
        }
        Op::Insertq {
            dst,
            src,
            field: Field::Immediate { len, index },
        } => {
            let mask = field_mask(len) << (index & 63);
            code.extend(movq(dst, 0, true)); // movq rax, dst
            code.extend(movq(src, 1, true)); // movq rcx, src
            code.extend(mov_rdx(!mask));
            code.extend([0x48, 0x21, 0xd0]); // and rax, rdx
            code.extend([0x48, 0xc1, 0xe1, index & 63]); // shl rcx, index
            code.extend(mov_rdx(mask));
            code.extend([0x48, 0x21, 0xd1]); // and rcx, rdx
            code.extend([0x48, 0x09, 0xc8]); // or rax, rcx
            code.extend(movq(dst, 0, false)); // movq dst, rax
        }
        _ => return None,
    }
    code.extend([0x5a, 0x59, 0x58, 0x9d]); // pop rdx; pop rcx; pop rax; popfq
    let end = stub + code.len() as u64;
    code.extend(jump(end, back)?);
    Some(code)
}

/// port-gellhorn: the title's zeroing loop ([`Op::ZeroLoop`]: `clzero`,
/// `add rax, 40h`, `cmp rax, limit`, `jb` back) as plain x86-64 at `stub`,
/// which jumps to `back`, the address after the `jb`: RAX run to where the
/// loop leaves it, the lines it passes zeroed in one `rep stosb`, the flags
/// of its last `cmp`, every other register as it was. None when `limit` is
/// RAX or RSP.
fn zero_loop_stub(limit: usize, stub: u64, back: u64) -> Option<Vec<u8>> {
    if limit == 0 || limit == 4 || limit > 15 {
        return None;
    }
    let l = limit as u8;
    let cmp = [0x48 | ((l >> 3) << 2), 0x39, 0xc0 | ((l & 7) << 3)]; // cmp rax, limit
    let mut code = vec![0x9c, 0x51, 0x57, 0x50]; // pushfq; push rcx; push rdi; push rax
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 40h
    code.extend(cmp);
    code.extend([0x72, 0xf7]); // jb to the add
    code.extend([0x5f, 0x48, 0x89, 0xc1, 0x48, 0x29, 0xf9]); // pop rdi (RAX at the start); mov rcx, rax; sub rcx, rdi
    code.extend([0x48, 0x83, 0xe7, 0xc0]); // and rdi, -64
    code.extend([0x50, 0x31, 0xc0, 0xfc, 0xf3, 0xaa, 0x58]); // push rax; xor eax, eax; cld; rep stosb; pop rax
    code.extend([0x5f, 0x59, 0x9d]); // pop rdi; pop rcx; popfq
    code.extend(cmp);
    let end = stub + code.len() as u64;
    code.extend(jump(end, back)?);
    Some(code)
}

/// The arithmetic flags of `cmp a, b` (of `a - b`).
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    let mut flags = 0;
    if a < b {
        flags |= CF;
    }
    if (r as u8).count_ones().is_multiple_of(2) {
        flags |= PF;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        flags |= AF;
    }
    if r == 0 {
        flags |= ZF;
    }
    if r >> 63 != 0 {
        flags |= SF;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        flags |= OF;
    }
    flags
}

/// A stretch of the zeroing loop's iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    /// Iterations run, 1 or more.
    iterations: u64,
    /// RAX after them.
    rax: u64,
    /// The arithmetic flags of the last one's `cmp`.
    flags: u32,
    /// That `cmp` found RAX below the limit: the loop goes on.
    more: bool,
}

/// The loop's next iterations from `rax`, `max` (1 or more) at most, as the
/// processor runs them: iteration k zeroes the line of `rax + 64k`, then
/// compares `rax + 64(k + 1)` with `limit`, going on while it is below. The
/// lines zeroed are the `iterations` lines from `rax`'s.
fn zero_loop_run(rax: u64, limit: u64, max: u64) -> Run {
    let start = u128::from(rax);
    let line = u128::from(LINE);
    // The iteration whose `cmp` first finds RAX not below, counted without
    // wrapping. RAX cannot wrap before it (a wrap passes every limit), only
    // at it: then the wrapped value is compared, as the processor does, and
    // the loop may go on from there.
    let until_end = (u128::from(limit).saturating_sub(start))
        .div_ceil(line)
        .max(1);
    let iterations = until_end.min(u128::from(max.max(1)));
    let after = (start + line * iterations) as u64;
    Run {
        iterations: iterations as u64,
        rax: after,
        flags: cmp_flags(after, limit),
        more: after < limit,
    }
}

/// Writable regions Windows named, remembered by a thread.
#[derive(Debug, Clone, Copy)]
struct Regions {
    /// Start, end, answers left (0: the slot is empty).
    slots: [(u64, u64, u32); 4],
    /// The slot the next region takes.
    next: usize,
}

impl Regions {
    const EMPTY: Regions = Regions {
        slots: [(0, 0, 0); 4],
        next: 0,
    };

    /// The end of a remembered region that holds `at`; each answer is one of
    /// the region's [`REGION_USES`].
    fn find(&mut self, at: u64) -> Option<u64> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(start, end, uses)| *uses > 0 && *start <= at && at < *end)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn remember(&mut self, start: u64, end: u64) {
        let i = self
            .slots
            .iter()
            .position(|s| s.2 == 0)
            .unwrap_or(self.next % self.slots.len());
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (start, end, REGION_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

/// Answers Windows gave a thread about the page after an instruction's: the
/// instruction's address, and whether that page is readable.
#[derive(Debug, Clone, Copy)]
struct Answers {
    slots: [Option<(u64, bool)>; 4],
    next: usize,
}

impl Answers {
    const EMPTY: Answers = Answers {
        slots: [None; 4],
        next: 0,
    };

    fn get(&self, at: u64) -> Option<bool> {
        self.slots
            .iter()
            .flatten()
            .find(|(a, _)| *a == at)
            .map(|(_, readable)| *readable)
    }

    fn put(&mut self, at: u64, readable: bool) {
        let i = self.next % self.slots.len();
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = Some((at, readable));
        }
        self.next = (i + 1) % self.slots.len();
    }
}

#[cfg(windows)]
thread_local! {
    static REGIONS: std::cell::Cell<Regions> = const { std::cell::Cell::new(Regions::EMPTY) };
    static ANSWERS: std::cell::Cell<Answers> = const { std::cell::Cell::new(Answers::EMPTY) };
}

/// Exceptions handled (diagnostics).
#[cfg(windows)]
static EMULATED: AtomicU64 = AtomicU64::new(0);
/// Questions to Windows about memory (diagnostics).
#[cfg(windows)]
static QUERIES: AtomicU64 = AtomicU64::new(0);
/// Bytes the zeroing loops zeroed (diagnostics).
#[cfg(windows)]
static ZEROED: AtomicU64 = AtomicU64::new(0);
/// The kinds of [`Op`] logged once, by [`Op::kind`]'s bits.
#[cfg(windows)]
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// A thread is replacing a `clwb` (see [`jump_over`]) or an `extrq` or
/// `insertq` (see [`patch_sse4a`]).
#[cfg(windows)]
static REPLACING: AtomicBool = AtomicBool::new(false);
/// The bytes of the stubs' room taken (under [`REPLACING`]).
#[cfg(windows)]
static STUBS_USED: AtomicU64 = AtomicU64::new(0);
/// The `extrq` and `insertq` replaced so far (diagnostics).
#[cfg(windows)]
static PATCHED: AtomicU64 = AtomicU64::new(0);
/// The `monitorx` and `mwaitx` replaced so far (diagnostics).
#[cfg(windows)]
static WAITS_PATCHED: AtomicU64 = AtomicU64::new(0);

/// `LARP_SSE4A_PATCH=1`: an `extrq` or `insertq` with immediates is replaced
/// the first time it faults by a jump to the same work in plain x86-64
/// ([`sse4a_stub`]), so that it never faults again. Intel processors have
/// neither (SSE4a is AMD's). On our ReVIctory-based engine (Xeon E5-2680
/// v4), one `insertq xmm0, xmm1, 16, 16` of the title (+0x2e7ff1, where it
/// packs half floats) faulted 450 to 2,300 times a second for a whole run,
/// each fault a trip into Windows and back through every vectored handler
/// (run play-20261201-215938); with the replacement, none a second and 12
/// places replaced (run play-20261202-003320). Off by default until a run
/// of larp's shows it; in unit tests always on.
///
/// From that engine (port-gellhorn, branch `up6`, `victory-loader`
/// `console_insn.rs` `patch_sse4a`, its `VICTORY_PATCH_SSE4A`), as foxhound
/// PR #386 does.
#[cfg(windows)]
pub(crate) fn sse4a_patch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(test) || std::env::var_os("LARP_SSE4A_PATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "console instructions: extrq and insertq with immediates are replaced by plain code at \
                 their first fault (LARP_SSE4A_PATCH=1)"
            );
        }
        on
    })
}

/// port-gellhorn: `LARP_CLZERO_PATCH=1` (off unless set): the title's
/// zeroing loop ([`Op::ZeroLoop`]) is replaced the first time it faults by a
/// jump to the same work in plain x86-64 ([`zero_loop_stub`]), so a processor
/// without `clzero` takes no exception there again. On this repository's Xeon
/// the loop faulted about 33,000 times a second in the city.
#[cfg(windows)]
pub(crate) fn clzero_patch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_CLZERO_PATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "console instructions: the clzero zeroing loop is replaced by plain code at its first fault \
                 (LARP_CLZERO_PATCH=1)"
            );
        }
        on
    })
}

/// port-gellhorn: `LARP_MWAITX_PATCH=1` (off unless set): a `monitorx` is
/// replaced at its first fault by a `nop` of its length and a `mwaitx` by
/// `pause; nop` ([`patch_wait`]), what [`apply`] does for them, so a
/// processor without them (Intel's) takes no exception there again. Neither
/// writes a register or a flag, and a wait may always end at once. On this
/// repository's Xeon the title's spin waits faulted about 24,000 times a
/// second in the open world (owner's session 20261206-195721).
#[cfg(windows)]
pub(crate) fn mwaitx_patch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(test) || std::env::var_os("LARP_MWAITX_PATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "console instructions: monitorx and mwaitx are replaced in place at their first fault \
                 (LARP_MWAITX_PATCH=1)"
            );
        }
        on
    })
}

/// `LARP_CLZERO_PTR_LOOP=1` (off unless set): the title's other zeroing
/// loop, `mov rax, ptr; add ptr, 40h; clzero; cmp ptr, limit; jb` back to
/// the `mov`, is done whole in one exception ([`zero_ptr`]) as the first
/// one is, instead of one exception per 64-byte line. eyyun's PR #1386
/// names the idiom (it rewrites both loops at load time); this emulator
/// took only the first. With it, the report of the exceptions handled
/// comes at info level with a count per kind.
#[cfg(windows)]
pub(crate) fn clzero_ptr_loop() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(test)
            || std::env::var("LARP_CLZERO_PTR_LOOP").is_ok_and(|v| {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
            });
        if on {
            tracing::info!(
                "console instructions: the clzero loop on a pointer register is done whole in one exception \
                 (LARP_CLZERO_PTR_LOOP=1)"
            );
        }
        on
    })
}

/// Exceptions handled by [`Op::kind`] (diagnostics).
#[cfg(windows)]
static BY_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// The other zeroing loop at `rip` ([`Op::ZeroLoopPtr`]) where its head
/// checks out and [`clzero_ptr_loop`] is on; else its `clzero` alone.
/// The head is read only from `rip`'s page, which the processor fetched
/// the `clzero` from.
#[cfg(windows)]
fn ptr_loop_or_clzero(op: Op, rip: u64, end: u64) -> (Op, u64) {
    let Op::ZeroLoopPtr { ptr, start, after, .. } = op else {
        return (op, end);
    };
    let same_page = start & !(PAGE - 1) == rip & !(PAGE - 1);
    if clzero_ptr_loop() && same_page && start < rip {
        let len = (rip - start) as usize;
        let mut head = [0u8; 10];
        // SAFETY: `len` (7 to 10) bytes before `Rip`, in its page.
        unsafe { std::ptr::copy_nonoverlapping(start as *const u8, head.as_mut_ptr(), len) };
        if head.get(..len).is_some_and(|h| ptr_loop_head(h, start, ptr)) {
            return (op, end);
        }
    }
    (Op::Clzero { addr32: false }, after)
}

/// Does the work of the instruction at `ctx.Rip` if it is one the console's
/// processor has and this one may lack. Returns -1
/// (`EXCEPTION_CONTINUE_EXECUTION`) when it did, `ctx` then holding the
/// state the instruction would have left; 0 when it did not, `ctx`
/// unchanged.
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
#[cfg(windows)]
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip;
    let mut bytes = [0u8; WINDOW];
    let room = (PAGE - (rip & (PAGE - 1))).min(WINDOW as u64) as usize;
    // SAFETY: `room` bytes from `Rip` stay inside its page, which the
    // processor fetched the instruction from.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), room) };
    // SAFETY: as above.
    unsafe { reread(rip, &mut bytes) };
    let mut decoded = classify(bytes.get(..room).unwrap_or(&[]), rip);
    if decoded.short && room < WINDOW && next_page_readable(rip) {
        // SAFETY: the rest of the window lies in the page after `Rip`'s,
        // which Windows said is readable.
        unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), WINDOW) };
        // SAFETY: as above.
        unsafe { reread(rip, &mut bytes) };
        decoded = classify(&bytes, rip);
    }
    let Some(op) = decoded.op else { return 0 };
    let (op, next) = ptr_loop_or_clzero(op, rip, decoded.next);
    decoded.next = next;
    let immediate = matches!(
        op,
        Op::Extrq { field: Field::Immediate { .. }, .. }
            | Op::Insertq { field: Field::Immediate { .. }, .. }
    );
    if immediate && sse4a_patch() {
        let len = decoded.next.wrapping_sub(rip) as usize;
        // SAFETY: the title's code, where the instruction just faulted, and
        // its bytes as decoded. Done or not, this pass is emulated below.
        unsafe { patch_sse4a(rip, op, bytes.get(..len).unwrap_or(&[])) };
    }
    if let Op::ZeroLoop { limit } = op
        && clzero_patch()
    {
        // SAFETY: as above; the jump covers the `clzero` and the start of
        // the `add`, which no thread runs (the `clzero` always faults here).
        unsafe { patch_zero_loop(rip, limit, decoded.next, bytes.get(..5).unwrap_or(&[])) };
    }
    if matches!(op, Op::Monitorx | Op::Mwaitx) && mwaitx_patch() {
        let len = decoded.next.wrapping_sub(rip) as usize;
        // SAFETY: as above; this pass is emulated below either way.
        unsafe { patch_wait(rip, op, bytes.get(..len).unwrap_or(&[])) };
    }
    // SAFETY: forwarded from the caller.
    if !unsafe { apply(ctx, op, decoded.next) } {
        return 0;
    }
    let (name, bit) = op.kind();
    if LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::debug!(
            at = format_args!("{rip:#x}"),
            "console instruction: emulating {name}"
        );
    }
    if let Some(c) = BY_KIND.get(bit.trailing_zeros() as usize) {
        c.fetch_add(1, Relaxed);
    }
    let count = EMULATED.fetch_add(1, Relaxed) + 1;
    if count >= REPORT_FROM && count.is_power_of_two() {
        if clzero_ptr_loop() {
            let kinds = KIND_NAMES
                .iter()
                .zip(&BY_KIND)
                .map(|(name, c)| (name, c.load(Relaxed)))
                .filter(|&(_, n)| n > 0)
                .map(|(name, n)| format!("{name} {n}"))
                .collect::<Vec<_>>()
                .join(", ");
            tracing::info!(
                emulated = count,
                memory_queries = QUERIES.load(Relaxed),
                zeroed_mib = ZEROED.load(Relaxed) >> 20,
                sse4a_replaced = PATCHED.load(Relaxed),
                "console instructions: {kinds}"
            );
        } else {
            tracing::debug!(
                emulated = count,
                memory_queries = QUERIES.load(Relaxed),
                zeroed_mib = ZEROED.load(Relaxed) >> 20,
                sse4a_replaced = PATCHED.load(Relaxed),
                "console instructions"
            );
        }
    }
    -1
}

/// Does `op`'s work on `ctx`, `next` the address after it. False when it
/// cannot be done (memory that may not be written), `ctx` then unchanged.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn apply(ctx: &mut CONTEXT, op: Op, next: u64) -> bool {
    match op {
        Op::Clzero { addr32 } => {
            let address = if addr32 {
                ctx.Rax & 0xffff_ffff
            } else {
                ctx.Rax
            };
            let line = address & !(LINE - 1);
            if writable_end(line).is_none() {
                return false;
            }
            // SAFETY: the line lies in a region Windows said is writable
            // (lines are aligned, regions are whole pages).
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, LINE as usize) };
        }
        Op::ZeroLoop { limit } => {
            let Some(limit) = gpr(ctx, limit).map(|r| *r) else {
                return false;
            };
            // SAFETY: forwarded from the caller.
            return unsafe { zero(ctx, limit, next) };
        }
        Op::ZeroLoopPtr { ptr, limit, start, after } => {
            // SAFETY: forwarded from the caller.
            return unsafe { zero_ptr(ctx, ptr, limit, start, after, next) };
        }
        Op::Rdpru => {
            // MPERF and APERF; any other register reads as zero.
            let value = if ctx.Rcx as u32 <= 1 {
                let mut count = 0i64;
                // SAFETY: writes the counter to a local.
                unsafe { QueryPerformanceCounter(&mut count) };
                count as u64
            } else {
                0
            };
            ctx.Rax = value & 0xffff_ffff;
            ctx.Rdx = value >> 32;
        }
        Op::Rdpid { reg } => {
            // SAFETY: no arguments; reads the thread's processor number.
            let processor = unsafe { GetCurrentProcessorNumber() };
            let Some(r) = gpr(ctx, reg) else { return false };
            *r = u64::from(processor);
        }
        Op::Monitorx => {}
        Op::Mwaitx => std::hint::spin_loop(),
        Op::Clwb { plain } => {
            let len = next.saturating_sub(ctx.Rip) as usize;
            // SAFETY: the instruction's bytes, which the processor fetched.
            let replaced = unsafe { jump_over(ctx.Rip, len) };
            // One that stays faults at every execution, and the title
            // writes whole buffers back with a loop of them: the caller
            // does such a loop in one exception, so it is left to the
            // caller wherever the caller knows it: in its plain encoding,
            // with enough of the page left for the caller to read.
            if !replaced && plain && PAGE - (ctx.Rip & (PAGE - 1)) >= CALLER_READS {
                return false;
            }
        }
        Op::Extrq { dst, field } => {
            // SAFETY: an exception's context carries the XMM registers.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(src) => match xmm.get(src) {
                    Some(s) => field_of(s.Low),
                    None => return false,
                },
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: extrq(d.Low, len, index),
                High: 0,
            };
        }
        Op::Insertq { dst, src, field } => {
            // SAFETY: as above.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let Some(&s) = xmm.get(src) else { return false };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(_) => field_of(s.High as u64),
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: insertq(d.Low, s.Low, len, index),
                High: 0,
            };
        }
        Op::Replaced | Op::Patched => return true,
    }
    ctx.Rip = next;
    true
}

/// The zeroing loop at `ctx.Rip`, `end` the address after its `jb`: runs
/// it to its end, region by region, or until a line that may not be written
/// or [`ZERO_BUDGET`]; then `Rip` stays at the `clzero` and the loop goes on
/// from there (with a fault of the processor's own at a line it may not
/// write). False when not even the first line may be written.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn zero(ctx: &mut CONTEXT, limit: u64, end: u64) -> bool {
    let mut rax = ctx.Rax;
    let mut flags = None;
    let mut zeroed = 0u64;
    let mut done = false;
    while zeroed < ZERO_BUDGET {
        let line = rax & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            break;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(rax, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` lines from `line`'s, which fit in the
        // writable region that holds it.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax;
        flags = Some(run.flags);
        if !run.more {
            done = true;
            break;
        }
    }
    let Some(flags) = flags else { return false };
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | flags;
    if done {
        ctx.Rip = end;
    }
    true
}

/// The other zeroing loop ([`Op::ZeroLoopPtr`]) at its `clzero`, `after`
/// the address after it, `start` its `mov`, `end` the address after its
/// `jb`: RAX's line is zeroed, then, while `ptr` is below `limit`, the
/// lines from `ptr`'s on, region by region as [`zero`] does, RAX left one
/// line behind `ptr` as the loop leaves it. Where it stops before the end
/// (a line that may not be written, or [`ZERO_BUDGET`]) the thread goes on
/// at the `cmp` after the `clzero` (nothing of `ptr` zeroed yet) or at
/// `start` (after a `cmp` that found `ptr` below), as the processor would.
/// False when RAX's line may not be written.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn zero_ptr(ctx: &mut CONTEXT, ptr: usize, limit: usize, start: u64, after: u64, end: u64) -> bool {
    let (Some(mut p), Some(limit)) = (gpr(ctx, ptr).map(|r| *r), gpr(ctx, limit).map(|r| *r)) else {
        return false;
    };
    let line = ctx.Rax & !(LINE - 1);
    if writable_end(line).is_none() {
        return false;
    }
    // SAFETY: a line in a region Windows said is writable.
    unsafe { std::ptr::write_bytes(line as *mut u8, 0, LINE as usize) };
    let mut zeroed = LINE;
    let mut rax = ctx.Rax;
    // Not below: the `cmp` ends the loop at once.
    let (mut rip, mut flags) = if p < limit { (after, None) } else { (end, Some(cmp_flags(p, limit))) };
    while p < limit && rip != end && zeroed < ZERO_BUDGET {
        let line = p & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            break;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(p, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` lines from `line`'s, which fit in the
        // writable region that holds it.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax.wrapping_sub(LINE);
        p = run.rax;
        flags = Some(run.flags);
        rip = if run.more { start } else { end };
    }
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    if let Some(r) = gpr(ctx, ptr) {
        *r = p;
    }
    if let Some(flags) = flags {
        ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | flags;
    }
    ctx.Rip = rip;
    true
}

/// The general register of this number in `ctx`.
#[cfg(windows)]
fn gpr(ctx: &mut CONTEXT, number: usize) -> Option<&mut u64> {
    Some(match number {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        15 => &mut ctx.R15,
        _ => return None,
    })
}

/// What Windows says of the region that holds `at`.
#[cfg(windows)]
fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    QUERIES.fetch_add(1, Relaxed);
    // SAFETY: the structure is plain data, which VirtualQuery fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: asks about an address, any address, into a local.
    (unsafe { VirtualQuery(at as *const _, &mut info, size) } != 0).then_some(info)
}

/// The end of the writable region that holds `at`, or None if `at` may not
/// be written. Writable: committed, read-write or execute-read-write (a
/// caching modifier aside; a guard page is not). Asks Windows only when the
/// thread remembers no such region.
#[cfg(windows)]
fn writable_end(at: u64) -> Option<u64> {
    let remembered = REGIONS.try_with(|r| {
        let mut regions = r.get();
        let end = regions.find(at);
        r.set(regions);
        end
    });
    if let Ok(Some(end)) = remembered {
        return Some(end);
    }
    let info = query(at)?;
    let protect = info.Protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if info.State != MEM_COMMIT || (protect != PAGE_READWRITE && protect != PAGE_EXECUTE_READWRITE)
    {
        return None;
    }
    let start = info.BaseAddress as u64;
    let end = start.saturating_add(info.RegionSize as u64);
    let _ = REGIONS.try_with(|r| {
        let mut regions = r.get();
        regions.remember(start, end);
        r.set(regions);
    });
    Some(end)
}

/// Whether the page after the one holding `rip` is readable, asked once per
/// address and thread.
#[cfg(windows)]
fn next_page_readable(rip: u64) -> bool {
    if let Ok(Some(readable)) = ANSWERS.try_with(|a| a.get().get(rip)) {
        return readable;
    }
    let page = (rip & !(PAGE - 1)).wrapping_add(PAGE);
    let readable = query(page).is_some_and(|info| {
        let readable = [
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        info.State == MEM_COMMIT
            && info.Protect & PAGE_GUARD == 0
            && readable.contains(&(info.Protect & 0xff))
    });
    let _ = ANSWERS.try_with(|a| {
        let mut answers = a.get();
        answers.put(rip, readable);
        a.set(answers);
    });
    readable
}

/// Puts a short jump to the next instruction over the first two bytes of
/// the `len`-byte instruction at `at`, so that a `clwb` there does not fault
/// again. Another thread may be running the same code, so the two bytes
/// change in one atomic store, which it sees whole or not at all (one that
/// faulted before it finds the jump and resumes: [`Op::Replaced`]); that
/// needs them inside one aligned 8-byte word, as they are at seven addresses
/// of eight. One thread replaces at a time, so that each gives the page back
/// the protection it found. False where any of this cannot be had: the
/// instruction is as it was.
///
/// # Safety
/// `len` bytes at `at` are code of the process.
#[cfg(windows)]
unsafe fn jump_over(at: u64, len: usize) -> bool {
    let word = at & !7;
    let shift = 8 * (at - word);
    // `EB rel8`: the displacement counts from the jump's end.
    let Some(Ok(displacement)) = len.checked_sub(2).map(i8::try_from) else {
        return false;
    };
    if shift > 48 {
        return false;
    }
    if REPLACING.swap(true, std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let jump = (0xeb | u64::from(displacement as u8) << 8) << shift;
    let mask = 0xffff << shift;
    let mut old = 0;
    // SAFETY: an aligned word of code, made writable while it changes and
    // given its protection back; the store is atomic, so a thread running
    // the code sees the old instruction or the jump.
    let replaced = unsafe {
        let writable = VirtualProtect(word as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old) != 0;
        if writable {
            let cell = AtomicU64::from_ptr(word as *mut u64);
            let _ = cell.fetch_update(Relaxed, Relaxed, |v| Some((v & !mask) | jump));
            VirtualProtect(word as *const _, 8, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, 2);
        }
        writable
    };
    REPLACING.store(false, std::sync::atomic::Ordering::Release);
    replaced
}

/// With [`sse4a_patch`]: the aligned 16 bytes that hold `rip`, from `rip`
/// on, read again into `bytes` in one load. [`replace`] changes them in one
/// store, and a copy byte by byte could hold some of the old instruction and
/// some of the jump; a processor with AVX makes the aligned load whole.
///
/// # Safety
/// `rip` is the faulting instruction's address.
#[cfg(windows)]
unsafe fn reread(rip: u64, bytes: &mut [u8; WINDOW]) {
    if !sse4a_patch() {
        return;
    }
    let off = (rip & 15) as usize;
    // SAFETY: the aligned 16 bytes lie in `Rip`'s page, which the processor
    // fetched the instruction from.
    let line: [u8; 16] = unsafe {
        std::mem::transmute(std::arch::x86_64::_mm_load_si128((rip & !15) as *const _))
    };
    if let (Some(to), Some(from)) = (bytes.get_mut(..16 - off), line.get(off..)) {
        to.copy_from_slice(from);
    }
}

/// [`sse4a_patch`]: replaces the `extrq` or `insertq` with immediates at
/// `at`, whose bytes are `code`, by a jump to its [`sse4a_stub`] (the bytes
/// after the jump are never run): whether it did. Not where the instruction
/// lies over the end of its aligned 16 bytes, nor while another thread
/// changes code ([`REPLACING`]): it is emulated then, and the next fault
/// there tries again.
///
/// # Safety
/// `at` is in the title's code, which stays mapped, and `code` is the
/// instruction there.
#[cfg(windows)]
unsafe fn patch_sse4a(at: u64, op: Op, code: &[u8]) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let len = code.len() as u64;
    if len < 5 || (at & 15) + len > 16 || REPLACING.swap(true, Acquire) {
        return false;
    }
    let back = at + len;
    // SAFETY: forwarded; this thread holds `REPLACING`.
    let replaced = unsafe { patch_held(at, code, |stub| sse4a_stub(op, stub, back)) };
    REPLACING.store(false, Release);
    if replaced {
        let n = PATCHED.fetch_add(1, Relaxed) + 1;
        tracing::info!(
            at = format_args!("{at:#x}"),
            replaced = n,
            "console instruction: {} replaced by plain code (LARP_SSE4A_PATCH)",
            op.kind().0
        );
    }
    replaced
}

/// port-gellhorn: [`clzero_patch`]: the zeroing loop at `at`, `end` the
/// address after its `jb`, replaced by a jump to its [`zero_loop_stub`] over
/// its first 5 bytes `code` (the rest is never run). Not where those 5 lie
/// over the end of their aligned 16 bytes, nor while another thread changes
/// code: it is emulated then, and the next fault there tries again.
///
/// # Safety
/// `at` is the loop's `clzero` in the title's code, which stays mapped, and
/// `code` its first 5 bytes.
#[cfg(windows)]
unsafe fn patch_zero_loop(at: u64, limit: usize, end: u64, code: &[u8]) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    if code.len() != 5 || (at & 15) + 5 > 16 || REPLACING.swap(true, Acquire) {
        return false;
    }
    // SAFETY: forwarded; this thread holds `REPLACING`.
    let replaced = unsafe { patch_held(at, code, |stub| zero_loop_stub(limit, stub, end)) };
    REPLACING.store(false, Release);
    if replaced {
        tracing::info!(
            at = format_args!("{at:#x}"),
            "console instruction: clzero loop replaced by plain code (LARP_CLZERO_PATCH)"
        );
    }
    replaced
}

/// port-gellhorn: [`mwaitx_patch`]: the `monitorx` or `mwaitx` at `at`,
/// whose bytes are `code`, replaced in place by a no-op of its length (see
/// there). Not where it lies over the end of its aligned 16 bytes, nor while
/// another thread changes code: it is emulated then, and the next fault
/// there tries again.
///
/// # Safety
/// `at` is in the title's code, which stays mapped, and `code` is the
/// instruction there.
#[cfg(windows)]
unsafe fn patch_wait(at: u64, op: Op, code: &[u8]) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let new: &[u8] = match (op, code.len()) {
        (Op::Monitorx, 3) => &[0x0f, 0x1f, 0x00],
        (Op::Monitorx, 4) => &[0x0f, 0x1f, 0x40, 0x00],
        (Op::Mwaitx, 3) => &[0xf3, 0x90, 0x90],
        (Op::Mwaitx, 4) => &[0xf3, 0x90, 0x66, 0x90],
        _ => return false,
    };
    if REPLACING.swap(true, Acquire) {
        return false;
    }
    // SAFETY: forwarded; this thread holds `REPLACING`.
    let replaced = unsafe { replace(at, code, new) };
    REPLACING.store(false, Release);
    if replaced {
        let n = WAITS_PATCHED.fetch_add(1, Relaxed) + 1;
        tracing::info!(
            at = format_args!("{at:#x}"),
            replaced = n,
            "console instruction: {} replaced in place (LARP_MWAITX_PATCH)",
            op.kind().0
        );
    }
    replaced
}

/// [`patch_sse4a`]'s and [`patch_zero_loop`]'s work, with [`REPLACING`]
/// held: the stub `body` makes for its address written to the room (made at
/// the first), then the jump to it over `code`. The room is taken only once
/// the jump is there.
///
/// # Safety
/// As [`patch_sse4a`].
#[cfg(windows)]
unsafe fn patch_held(at: u64, code: &[u8], body: impl FnOnce(u64) -> Option<Vec<u8>>) -> bool {
    use std::sync::atomic::Ordering::Release;
    if STUBS.load(Relaxed) == 0 {
        STUBS.store(near(at).unwrap_or(NO_STUBS), Release);
    }
    let base = STUBS.load(Relaxed);
    if base == NO_STUBS {
        return false;
    }
    let used = STUBS_USED.load(Relaxed);
    let stub = base + used;
    let (Some(body), Some(jump)) = (body(stub), jump(at, stub)) else {
        return false;
    };
    if used + body.len() as u64 > STUBS_LEN {
        return false;
    }
    let mut new = [0x90u8; 16];
    new[..5].copy_from_slice(&jump);
    // SAFETY: room of ours that nothing runs yet; then the title's code.
    let done = unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        FlushInstructionCache(GetCurrentProcess(), stub as *const _, body.len());
        replace(at, code, &new[..code.len()])
    };
    if done {
        STUBS_USED.store(used + (body.len() as u64).next_multiple_of(16), Relaxed);
    }
    done
}

/// Room for code within reach of a `jmp rel32` at `at`.
#[cfg(windows)]
fn near(at: u64) -> Option<u64> {
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000u64)
        .step_by(0x10_0000)
        .flat_map(|d| [at.checked_sub(d), at.checked_add(d)])
        .flatten()
        .find_map(|place| {
            // SAFETY: reserves free memory at that address, or fails.
            let got = unsafe {
                VirtualAlloc(
                    place as *const _,
                    STUBS_LEN as usize,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            } as u64;
            (got != 0).then_some(got)
        })
}

/// Replaces the bytes `was` at `at` by `new`, as long and inside one aligned
/// 16 bytes, in one store that a thread running the code sees whole or not at
/// all: whether `new` is there now. The caller holds [`REPLACING`], so that
/// each change gives the page back the protection it found.
///
/// # Safety
/// `at` is in code that stays mapped, and `new` does for it what `was` does.
#[cfg(windows)]
unsafe fn replace(at: u64, was: &[u8], new: &[u8]) -> bool {
    use std::arch::x86_64::cmpxchg16b;
    use std::sync::atomic::Ordering::SeqCst;
    let off = (at & 15) as usize;
    let n = was.len();
    if new.len() != n || off + n > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    let word = (at & !15) as *mut u128;
    let mut old = 0;
    // SAFETY: the aligned 16 bytes lie in one page of mapped code, made
    // writable for the store and given their protection back; the processor
    // has the instruction (asked above).
    unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // What is there (zeros are replaced by zeros).
        let mut now = cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
        let done = loop {
            let mut bytes = now.to_le_bytes();
            let here = &mut bytes[off..off + n];
            if here == new {
                break true;
            }
            if here != was {
                break false;
            }
            here.copy_from_slice(new);
            let there = cmpxchg16b(word, now, u128::from_le_bytes(bytes), SeqCst, SeqCst);
            if there == now {
                break true;
            }
            now = there;
        };
        VirtualProtect(word.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
        done
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    /// port-gellhorn: tests that replace code run one at a time, since a
    /// fault while another thread holds [`REPLACING`] is only emulated.
    static REPLACERS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

    /// port-gellhorn: the zeroing loop's stub ([`zero_loop_stub`]), run on
    /// this processor: RAX where the loop leaves it (from an unaligned start,
    /// five passes) and the five lines it passes zeroed, nothing around them.
    /// R11 is the limit, as the title has it.
    #[test]
    fn the_zeroing_loop_stub_does_what_the_loop_does() {
        // SAFETY: memory of our own; the code written there is run once.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as u64;
            let data = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as u64;
            assert!(page != 0 && data != 0);
            std::ptr::write_bytes(data as *mut u8, 0xab, 4096);
            let start = data + 64 + 8;
            let limit = start + 64 * 5 - 10;
            let mut code = vec![0x49, 0xbb]; // mov r11, limit
            code.extend(limit.to_le_bytes());
            code.extend([0x48, 0xb8]); // mov rax, start
            code.extend(start.to_le_bytes());
            let back = page + 0x200;
            code.extend(zero_loop_stub(11, page + code.len() as u64, back).unwrap());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            *(back as *mut u8) = 0xc3; // ret
            let run: extern "C" fn() -> u64 = std::mem::transmute(page);
            assert_eq!(run(), start + 64 * 5);
            let bytes = std::slice::from_raw_parts(data as *const u8, 4096);
            assert!(bytes[..64].iter().all(|&b| b == 0xab));
            assert!(bytes[64..64 * 6].iter().all(|&b| b == 0));
            assert!(bytes[64 * 6..].iter().all(|&b| b == 0xab));
            assert!(zero_loop_stub(0, page, back).is_none() && zero_loop_stub(4, page, back).is_none());
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
            VirtualFree(data as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The other zeroing loop (`mov rax, r10; add r10, 40h; clzero; cmp r10,
    /// r11; jb` to the `mov`), faulting at its `clzero`, is done whole: RAX's
    /// line and the lines from R10's below R11, RAX one line behind R10, the
    /// flags of the last `cmp`, and on after the `jb`. With R10 not below
    /// R11, only RAX's line, and on after the `jb`.
    #[test]
    fn the_pointer_zeroing_loop_is_done_in_one_exception() {
        let code = [
            0x4c, 0x89, 0xd0, 0x49, 0x83, 0xc2, 0x40, 0x0f, 0x01, 0xfc, 0x4d, 0x39, 0xda, 0x72, 0xf1,
        ];
        // SAFETY: memory of our own; the contexts are ours.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as u64;
            let data = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as u64;
            assert!(page != 0 && data != 0);
            let start = page + 0x100;
            std::ptr::copy_nonoverlapping(code.as_ptr(), start as *mut u8, code.len());
            let at = start + 7;
            assert_eq!(
                classify(&code[7..], at).op,
                Some(Op::ZeroLoopPtr { ptr: 10, limit: 11, start, after: at + 3 })
            );
            assert!(ptr_loop_head(&code[..7], start, 10));
            assert!(!ptr_loop_head(&code[..7], start, 11));
            for (lines, from_line) in [(10u64, 1u64), (1, 1), (0, 4)] {
                std::ptr::write_bytes(data as *mut u8, 0xab, 4096);
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = at;
                // As the head leaves them: RAX the line before R10's.
                context.Rax = data + 64 * (from_line - 1) + 8;
                context.R10 = data + 64 * from_line + 8;
                context.R11 = data + 64 * (from_line + lines);
                assert_eq!(emulate(&mut context), -1);
                assert_eq!(context.Rip, start + code.len() as u64);
                let left = from_line + lines;
                let bytes = std::slice::from_raw_parts(data as *const u8, 4096);
                let (zero, kept) = bytes.split_at(64 * left as usize);
                assert!(zero[64 * (from_line as usize - 1)..].iter().all(|&b| b == 0), "{lines} lines");
                assert!(kept.iter().all(|&b| b == 0xab), "{lines} lines");
                assert_eq!(context.R10, data + 64 * left + 8);
                assert_eq!(context.Rax, if lines == 0 { data + 64 * (from_line - 1) + 8 } else { context.R10 - 64 });
                assert_eq!(context.EFlags & ARITHMETIC, cmp_flags(context.R10, context.R11));
            }
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
            VirtualFree(data as *mut _, 0, MEM_RELEASE);
        }
    }

    /// `extrq` and `insertq` with immediates are replaced at their first
    /// fault by plain code that gives what the emulation gives, the flags and
    /// the high quadword's zero alike; a thread that faulted before the
    /// replacement resumes at it. One over the end of its aligned 16 bytes,
    /// and the register forms, are emulated each time and left as they are.
    #[test]
    fn sse4a_immediates_become_plain_code_at_their_first_fault() {
        let _one = REPLACERS.lock().unwrap_or_else(|e| e.into_inner());
        let cases: [(&[u8], Op); 4] = [
            // insertq xmm0, xmm1, 16, 16 (the title's), and one with a 66
            // before it
            (
                &[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10],
                Op::Insertq { dst: 0, src: 1, field: Field::Immediate { len: 16, index: 16 } },
            ),
            (
                &[0x66, 0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x3c],
                Op::Insertq { dst: 0, src: 1, field: Field::Immediate { len: 8, index: 60 } },
            ),
            // extrq xmm0, 12, 20 and extrq xmm0, 0 (64), 0
            (
                &[0x66, 0x0f, 0x78, 0xc0, 0x0c, 0x14],
                Op::Extrq { dst: 0, field: Field::Immediate { len: 12, index: 20 } },
            ),
            (
                &[0x66, 0x0f, 0x78, 0xc0, 0x00, 0x00],
                Op::Extrq { dst: 0, field: Field::Immediate { len: 0, index: 0 } },
            ),
        ];
        // SAFETY: memory of our own, written and run inside it; the contexts
        // are ours.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as u64;
            assert_ne!(page, 0);
            for (k, (insn, op)) in cases.into_iter().enumerate() {
                assert_eq!(classify(insn, 0).op, Some(op), "decoded as meant");
                // fn(rcx: *mut [u64; 4]): xmm0 and xmm1 from it, the
                // instruction at 16, xmm0 back.
                let f = page + 64 * k as u64;
                let mut code = vec![0xf3, 0x0f, 0x6f, 0x01, 0xf3, 0x0f, 0x6f, 0x49, 0x10];
                code.resize(16, 0x90);
                code.extend(insn);
                code.extend([0xf3, 0x0f, 0x7f, 0x01, 0xc3]);
                std::ptr::copy_nonoverlapping(code.as_ptr(), f as *mut u8, code.len());
                let at = f + 16;
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = at;
                assert_eq!(emulate(&mut context), -1);
                assert_eq!(context.Rip, at + insn.len() as u64);
                assert_eq!(*(at as *const u8), 0xe9, "a jump: {op:?}");
                context.Rip = at;
                assert_eq!(emulate(&mut context), -1, "resumes at the jump");
                assert_eq!(context.Rip, at);
                let run: extern "system" fn(*mut [u64; 4]) = std::mem::transmute(f);
                for (low, high, src) in [
                    (0x0123_4567_89ab_cdefu64, 0x1111u64, 0xfedc_ba98_7654_3210u64),
                    (u64::MAX, u64::MAX, 0),
                    (0, 7, u64::MAX),
                ] {
                    let mut regs = [low, high, src, 0x2222];
                    run(&mut regs);
                    let want = match op {
                        Op::Insertq { field: Field::Immediate { len, index }, .. } => {
                            insertq(low, src, len, index)
                        }
                        Op::Extrq { field: Field::Immediate { len, index }, .. } => {
                            extrq(low, len, index)
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(regs[..2], [want, 0], "{op:?} on {low:#x}");
                }
            }
            // Over the end of its aligned 16 bytes (at 12 of them), and
            // `extrq xmm0, xmm1`: emulated, left as they are.
            for (at, insn) in [
                (page + 0x10c, &[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10][..]),
                (page + 0x150, &[0x66, 0x0f, 0x79, 0xc1][..]),
            ] {
                std::ptr::copy_nonoverlapping(insn.as_ptr(), at as *mut u8, insn.len());
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = at;
                assert_eq!(emulate(&mut context), -1);
                assert_eq!(context.Rip, at + insn.len() as u64);
                assert_eq!(std::slice::from_raw_parts(at as *const u8, insn.len()), insn);
            }
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
        assert!(
            sse4a_stub(Op::Insertq { dst: 0, src: 1, field: Field::Register(1) }, 0x1000, 0x2000)
                .is_none()
        );
        // Registers 8 to 15 take REX.R.
        assert_eq!(movq(9, 1, true), [0x66, 0x4c, 0x0f, 0x7e, 0xc9]);
        assert_eq!(movq(2, 0, false), [0x66, 0x48, 0x0f, 0x6e, 0xd0]);
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
    }

    /// port-gellhorn: `monitorx` (plain and with 67) and `mwaitx` are
    /// replaced in place at their first fault by a no-op of their length; a
    /// thread that faulted before the replacement resumes at it; a locked
    /// `nop` (which does fault) is not taken for one; the code then runs.
    #[test]
    fn monitorx_and_mwaitx_become_no_ops_at_their_first_fault() {
        let cases: [(&[u8], &[u8]); 3] = [
            (&[0x0f, 0x01, 0xfa], &[0x0f, 0x1f, 0x00]),
            (&[0x67, 0x0f, 0x01, 0xfa], &[0x0f, 0x1f, 0x40, 0x00]),
            (&[0x0f, 0x01, 0xfb], &[0xf3, 0x90, 0x90]),
        ];
        let _one = REPLACERS.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(classify(&[0xf0, 0x0f, 0x1f, 0x00], 0).op, None);
        // SAFETY: memory of our own, written and run inside it; the contexts
        // are ours.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as u64;
            assert_ne!(page, 0);
            for (k, (insn, new)) in cases.into_iter().enumerate() {
                let at = page + 16 * k as u64;
                std::ptr::copy_nonoverlapping(insn.as_ptr(), at as *mut u8, insn.len());
                *((at + insn.len() as u64) as *mut u8) = 0xc3;
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = at;
                assert_eq!(emulate(&mut context), -1);
                assert_eq!(context.Rip, at + insn.len() as u64);
                assert_eq!(std::slice::from_raw_parts(at as *const u8, insn.len()), new);
                context.Rip = at;
                assert_eq!(emulate(&mut context), -1, "resumes at the no-op");
                assert_eq!(context.Rip, at);
                let run: extern "system" fn() = std::mem::transmute(at);
                run();
            }
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }
}
