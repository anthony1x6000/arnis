//! Prefetch: downloads the inputs of regions ahead of fast players (`--prewarm`), so their
//! tiles later run on a warm cache. A cold tile spends most of its time downloading OSM
//! tiles, elevation, land cover and Overture; a warm one only generates.
//!
//! One process at a time with one thread, below the tile workers: it never takes a region
//! a worker is generating or one that is already there, and it only ever fills the cache.

use super::tiles::{self, Job};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Seconds of flight ahead whose regions are fetched.
pub const LEAD_SECS: f64 = 20.0;
const NAME: &str = "prefetch";

pub struct Fetched {
    pub rx: i32,
    pub rz: i32,
    pub result: Result<(), String>,
    pub secs: f64,
}

/// Which corridor region to fetch next. Each region is tried once a session: a failed
/// prewarm still leaves what it got in the cache, and the tile retries the rest itself.
#[derive(Default)]
pub struct Queue {
    tried: HashSet<(i32, i32)>,
    busy: Option<(i32, i32)>,
}

impl Queue {
    pub fn idle(&self) -> bool {
        self.busy.is_none()
    }

    /// The first region of `corridor` not tried yet that `skip` lets through.
    pub fn pick(
        &self,
        corridor: &[(i32, i32)],
        skip: impl Fn((i32, i32)) -> bool,
    ) -> Option<(i32, i32)> {
        if !self.idle() {
            return None;
        }
        corridor
            .iter()
            .copied()
            .find(|r| !self.tried.contains(r) && !skip(*r))
    }

    pub fn start(&mut self, r: (i32, i32)) {
        self.tried.insert(r);
        self.busy = Some(r);
    }

    pub fn finish(&mut self) {
        self.busy = None;
    }
}

pub struct Prefetcher {
    pub queue: Queue,
    jobs: Sender<Job>,
    done: Receiver<Fetched>,
    child: Arc<Mutex<Option<Child>>>,
}

impl Prefetcher {
    /// A prefetch process works in its own staging world, `index` past the tile workers',
    /// with the tile flags, so it fetches exactly what a tile of the same region reads.
    pub fn new(
        world_dir: &Path,
        index: usize,
        flags: Vec<String>,
        env: Vec<(String, String)>,
    ) -> Result<Self, String> {
        let exe =
            std::env::current_exe().map_err(|e| format!("Cannot find the arnis program: {e}"))?;
        let staging = tiles::prepare_staging(world_dir, index, i32::MAX / 2)?;
        let name = tiles::staging_name(index);
        let output_dir = tiles::live_root(world_dir);
        let child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let (tx, rx) = channel::<Job>();
        let (done_tx, done) = channel();
        let slot = child.clone();
        std::thread::spawn(move || {
            for job in rx {
                let start = Instant::now();
                let cmd = command(&exe, &output_dir, &name, &job, &flags, &env, &staging);
                let result = cmd.and_then(|c| tiles::run_child(c, &slot, &log_path(&staging)));
                let sent = done_tx.send(Fetched {
                    rx: job.rx,
                    rz: job.rz,
                    result,
                    secs: start.elapsed().as_secs_f64(),
                });
                if sent.is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            queue: Queue::default(),
            jobs: tx,
            done,
            child,
        })
    }

    pub fn dispatch(&mut self, job: Job) {
        self.queue.start((job.rx, job.rz));
        let _ = self.jobs.send(job);
    }

    pub fn try_recv(&mut self) -> Option<Fetched> {
        let done = self.done.try_recv().ok()?;
        self.queue.finish();
        Some(done)
    }

    pub fn kill(&self) {
        if let Some(child) = self.child.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let _ = child.kill();
        }
    }
}

fn log_path(staging: &Path) -> PathBuf {
    staging.join(format!("{NAME}.log"))
}

/// The command line of a prefetch: a tile's, plus `--prewarm`.
pub fn prefetch_args(output_dir: &Path, name: &str, job: &Job, flags: &[String]) -> Vec<String> {
    let mut a = vec![
        "--one-world".to_string(),
        format!("--output-dir={}", output_dir.display()),
        format!("--world-name={name}"),
        format!(
            "--bbox={},{},{},{}",
            job.bbox.min().lat(),
            job.bbox.min().lng(),
            job.bbox.max().lat(),
            job.bbox.max().lng()
        ),
    ];
    a.extend(flags.iter().cloned());
    a.push("--prewarm".to_string());
    a
}

fn command(
    exe: &Path,
    output_dir: &Path,
    name: &str,
    job: &Job,
    flags: &[String],
    env: &[(String, String)],
    staging: &Path,
) -> Result<Command, String> {
    let log = fs::File::create(log_path(staging)).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(exe);
    cmd.args(prefetch_args(output_dir, name, job, flags))
        .envs(env.iter().map(|(k, v)| (k, v)))
        // Downloads, not generation: one thread leaves the cores to the tile workers.
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::Args;
    use crate::coordinate_system::geographic::LLBBox;
    use clap::Parser;

    #[test]
    fn each_region_is_tried_once_and_one_at_a_time() {
        let mut q = Queue::default();
        let corridor = [(1, 0), (2, 0), (3, 0)];
        assert_eq!(q.pick(&corridor, |_| false), Some((1, 0)));
        q.start((1, 0));
        assert_eq!(q.pick(&corridor, |_| false), None, "busy");
        q.finish();
        assert_eq!(q.pick(&corridor, |_| false), Some((2, 0)));
    }

    #[test]
    fn regions_the_workers_have_are_skipped() {
        let q = Queue::default();
        let corridor = [(1, 0), (2, 0), (3, 0)];
        assert_eq!(q.pick(&corridor, |r| r.0 < 3), Some((3, 0)));
        assert_eq!(q.pick(&corridor, |_| true), None);
    }

    #[test]
    fn a_prefetch_is_a_tile_run_that_only_prewarms() {
        let job = Job {
            rx: 2,
            rz: -1,
            bbox: LLBBox::from_str("43.45,-80.49,43.4546,-80.48366").unwrap(),
        };
        let flags = vec!["--live-tile".to_string(), "--scale=1".to_string()];
        let mut argv = vec!["arnis".to_string()];
        argv.extend(prefetch_args(Path::new("/w/live"), "staging-2", &job, &flags));
        let back = Args::try_parse_from(argv).unwrap();
        assert!(back.prewarm && back.one_world && back.live.tile);
        assert_eq!(back.scale, 1.0);
    }
}
