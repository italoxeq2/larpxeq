//! Even frame pacing of the title's presents (`LARP_PACE_FPS=<fps>`, e.g. `15`).
//!
//! Frame generation (XeSS FG, MVFG) places its generated picture halfway
//! between two of the title's frames, so it looks even only when those frames
//! come at an even rate. A GPU-bound title on a slow card presents at 58 to
//! 80 ms one frame to the next (a GTX 1660 at about 14 fps): the generated
//! pictures land early or late and the motion judders. Each present here waits
//! for its slot on a fixed grid (`1 / fps` apart), sleeping to about 2 ms
//! before it (the process runs at a 1 ms timer, `timeBeginPeriod`) and
//! spinning the rest, so the title's frames leave at the same interval. A
//! frame later than its slot by more than half an interval starts the grid
//! again from now instead of hurrying the next ones.
//!
//! Even pacing (`LARP_EVEN_PACING`, on unless `0`): a late frame never makes
//! the next one shorter to catch up. Catching up gave, at 56 ms frames on a
//! 50 ms grid, presents 56 and 44 ms apart in turn (judder); now each late
//! present starts the grid again from itself, so presents are never closer
//! than one interval. As `shadder6/SHADDER` and `MrEikka/jaxe` (`frame.rs`,
//! `LARP_EVEN_PACING`/`JAXE_EVEN_PACING`, GPL-3.0) do for the title's frame
//! clock; here at the present.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Sleep up to this long before a slot, then spin.
const SPIN: Duration = Duration::from_millis(2);

/// The interval asked for (`LARP_PACE_FPS`, 5 to 120; anything else: off).
fn interval() -> Option<Duration> {
    static INTERVAL: OnceLock<Option<Duration>> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        let fps: f64 = std::env::var("LARP_PACE_FPS").ok()?.trim().parse().ok()?;
        if !(5.0..=120.0).contains(&fps) {
            tracing::warn!(fps, "LARP_PACE_FPS: out of 5 to 120; off");
            return None;
        }
        tracing::info!(fps, "frame pacing: the title's presents leave on an even grid (LARP_PACE_FPS)");
        Some(Duration::from_secs_f64(1.0 / fps))
    })
}

/// The next slot on the grid, once the first present set it.
static NEXT: Mutex<Option<Instant>> = Mutex::new(None);

/// Whether a late frame starts the grid again at once (`LARP_EVEN_PACING`).
fn even() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_EVEN_PACING").map_or(true, |v| v.trim() != "0"))
}

/// Where the next present goes given its slot `next` and the time `now`:
/// how long to wait, and the slot after it.
fn plan(next: Option<Instant>, now: Instant, interval: Duration) -> (Duration, Instant) {
    plan_with(next, now, interval, even())
}

fn plan_with(next: Option<Instant>, now: Instant, interval: Duration, even: bool) -> (Duration, Instant) {
    match next {
        Some(slot) if slot >= now => (slot - now, slot + interval),
        // Late by less than half an interval, catching up: no wait, the grid holds.
        Some(slot) if !even && now - slot < interval / 2 => (Duration::ZERO, slot + interval),
        // Late by more (a load, a hitch): the grid starts again from now.
        _ => (Duration::ZERO, now + interval),
    }
}

/// Before the title's present: waits for its slot on the grid.
pub(crate) fn before_present() {
    let Some(interval) = interval() else { return };
    let now = Instant::now();
    let wait = {
        let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
        let (wait, after) = plan(*next, now, interval);
        *next = Some(after);
        wait
    };
    if wait.is_zero() {
        return;
    }
    let _zone = larp_tracy::zone!("frame pacing: wait");
    let deadline = now + wait;
    if wait > SPIN {
        std::thread::sleep(wait - SPIN);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

#[cfg(test)]
#[test]
fn the_grid_waits_holds_and_restarts() {
    let t = Instant::now();
    let i = Duration::from_millis(66);
    // First present: no slot yet, the grid starts.
    assert_eq!(plan(None, t, i), (Duration::ZERO, t + i));
    // Early by 10 ms: waits for the slot, the next is one interval on.
    let slot = t + i;
    assert_eq!(plan(Some(slot), slot - Duration::from_millis(10), i), (Duration::from_millis(10), slot + i));
    // Late by 20 ms (under half), catching up: no wait, grid kept.
    assert_eq!(plan_with(Some(slot), slot + Duration::from_millis(20), i, false), (Duration::ZERO, slot + i));
    // Late by 40 ms (over half): grid restarts from now.
    let late = slot + Duration::from_millis(40);
    assert_eq!(plan_with(Some(slot), late, i, false), (Duration::ZERO, late + i));
}

#[test]
fn even_pacing_never_shortens_after_a_late_frame() {
    let t = Instant::now();
    let i = Duration::from_millis(50);
    let slot = t + i;
    // Early: waits as before.
    assert_eq!(plan_with(Some(slot), slot - Duration::from_millis(5), i, true), (Duration::from_millis(5), slot + i));
    // Late by 6 ms: the next present is a whole interval after this one, not 44 ms.
    let late = slot + Duration::from_millis(6);
    assert_eq!(plan_with(Some(slot), late, i, true), (Duration::ZERO, late + i));
}
