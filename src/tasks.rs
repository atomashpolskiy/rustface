//! Runs tasks that need the results of other ones, using several threads.

use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;

/// Adjacent bands compute some of the same rows of earlier layers, so do not make them smaller than this.
const MIN_ROWS_PER_BAND: usize = 5;

/// The number of rows of the image for each task. Smaller tasks need less memory, but have more overhead.
const ROWS_PER_TASK: usize = 32;

/// Computes the result of a task from those of others.
type Work<'a, T> = Box<dyn FnOnce(&Inputs<T>) -> T + Send + 'a>;

/// The results that a task needs, with the indices of the tasks that computed them.
pub struct Inputs<T>(Vec<(usize, Arc<T>)>);

impl<T> Inputs<T> {
    pub fn get(&self, task: usize) -> &T {
        let input = self.0.iter().find(|(index, _)| *index == task);
        &input.expect("the task needs this result").1
    }
}

struct Task<'a, T> {
    work: Option<Work<'a, T>>,
    /// The results that are available.
    inputs: Vec<(usize, Arc<T>)>,
    /// The number of tasks to wait for.
    missing_inputs: usize,
    /// The tasks that need the result.
    dependents: Vec<usize>,
    /// A task that has to wait for this one, but does not need the result.
    next: Option<usize>,
}

pub struct Tasks<'a, T> {
    tasks: Vec<Task<'a, T>>,
    threads: usize,
}

impl<'a, T: Send + Sync> Tasks<'a, T> {
    pub fn new(threads: usize) -> Self {
        Tasks {
            tasks: Vec::new(),
            threads,
        }
    }

    /// The index of the next task that is added.
    pub fn next_index(&self) -> usize {
        self.tasks.len()
    }

    /// Divide the rows of an image. There are more bands than threads, as some threads may be slower than others.
    pub fn divide(&self, rows: usize) -> Rows {
        let bands = match self.threads {
            1 => 1,
            threads => 2 * threads,
        };
        let mut parts = Vec::new();
        for band in (0..rows).step_by(rows.div_ceil(bands)) {
            let end = (band + rows.div_ceil(bands)).min(rows);
            parts.extend((band..end).step_by(ROWS_PER_TASK).map(|start| Part {
                start,
                is_new_band: start == band,
            }));
        }
        Rows {
            count: rows,
            parts: parts.into(),
            first_task: 0,
        }
    }

    /// Add a task that needs the results of earlier ones, given by their indices. It also waits for the task `previous`.
    pub fn add(
        &mut self,
        previous: Option<usize>,
        inputs: impl IntoIterator<Item = usize>,
        work: impl FnOnce(&Inputs<T>) -> T + Send + 'a,
    ) {
        let index = self.tasks.len();
        let mut missing_inputs = 0;
        for input in inputs {
            self.tasks[input].dependents.push(index);
            missing_inputs += 1;
        }
        if let Some(previous) = previous {
            self.tasks[previous].next = Some(index);
            missing_inputs += 1;
        }
        self.tasks.push(Task {
            work: Some(Box::new(work)),
            inputs: Vec::new(),
            missing_inputs,
            dependents: Vec::new(),
            next: None,
        });
    }

    /// Returns the results that no other task needs, in the order in which the tasks were added.
    ///
    /// Of the tasks that can start, the one that was added last goes first. That way, results are used soon, and do not
    /// stay in memory for long.
    pub fn run(self) -> Vec<T> {
        let ready = (0..self.tasks.len())
            .filter(|&index| self.tasks[index].missing_inputs == 0)
            .collect();
        let queue = Queue {
            state: Mutex::new(State {
                unfinished: self.tasks.len(),
                tasks: self.tasks,
                ready,
                results: Vec::new(),
                panicked: false,
            }),
            changed: Condvar::new(),
        };
        thread::scope(|scope| {
            for _ in 1..self.threads {
                let thread = thread::Builder::new().spawn_scoped(scope, || queue.work());
                if thread.is_err() {
                    break; // The system does not allow more threads.
                }
            }
            queue.work();
        });
        let mut results = queue.state.into_inner().unwrap().results;
        results.sort_unstable_by_key(|&(index, _)| index);
        results.into_iter().map(|(_, result)| result).collect()
    }
}

struct State<'a, T> {
    tasks: Vec<Task<'a, T>>,
    /// The tasks that can start.
    ready: BinaryHeap<usize>,
    unfinished: usize,
    results: Vec<(usize, T)>,
    panicked: bool,
}

impl<T> State<'_, T> {
    fn finish(&mut self, index: usize, result: T) {
        self.unfinished -= 1;
        if let Some(next) = self.tasks[index].next {
            self.input_finished(next);
        }
        let dependents = std::mem::take(&mut self.tasks[index].dependents);
        if dependents.is_empty() {
            self.results.push((index, result));
            return;
        }
        let result = Arc::new(result);
        for dependent in dependents {
            let input = (index, Arc::clone(&result));
            self.tasks[dependent].inputs.push(input);
            self.input_finished(dependent);
        }
    }

    fn input_finished(&mut self, index: usize) {
        let task = &mut self.tasks[index];
        task.missing_inputs -= 1;
        if task.missing_inputs == 0 {
            self.ready.push(index);
        }
    }
}

struct Queue<'a, T> {
    state: Mutex<State<'a, T>>,
    /// Notified if there may be something to do for threads that are waiting.
    changed: Condvar,
}

impl<'a, T> Queue<'a, T> {
    fn lock(&self) -> MutexGuard<'_, State<'a, T>> {
        self.state.lock().unwrap()
    }

    /// Run tasks until all of them are finished.
    fn work(&self) {
        let _guard = StopOnPanic(self);
        let mut state = self.lock();
        while state.unfinished > 0 && !state.panicked {
            let Some(index) = state.ready.pop() else {
                state = self.changed.wait(state).unwrap();
                continue;
            };
            let task = &mut state.tasks[index];
            let work = task.work.take().expect("tasks run once");
            let inputs = Inputs(std::mem::take(&mut task.inputs));
            drop(state);

            let result = work(&inputs);
            drop(inputs);

            state = self.lock();
            state.finish(index, result);
            if state.unfinished == 0 {
                self.changed.notify_all();
            }
            // This thread runs one of the tasks itself.
            for _ in 1..state.ready.len() {
                self.changed.notify_one();
            }
        }
    }
}

/// Stops the other threads if a task panics. They would wait for its result forever.
struct StopOnPanic<'q, 'a, T>(&'q Queue<'a, T>);

impl<T> Drop for StopOnPanic<'_, '_, T> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.lock().panicked = true;
            self.0.changed.notify_all();
        }
    }
}

/// The rows of an image or feature map.
///
/// They consist of bands, which can be computed at the same time by different threads. To do so, some rows of earlier
/// layers have to be computed for both of two adjacent bands. Bands consist of parts, which are computed one after the
/// other, each by its own task. These continue where the previous one stopped, so they do not compute anything twice.
/// Only the parts that are still needed are in memory.
#[derive(Clone)]
pub struct Rows {
    count: usize,
    parts: Arc<[Part]>,
    /// The index of the task for the first part.
    first_task: usize,
}

struct Part {
    start: usize,
    is_new_band: bool,
}

impl Rows {
    pub fn count(&self) -> usize {
        self.count
    }

    /// Divide the rows of a map that is computed from this one, such that each part can be computed as soon as possible.
    ///
    /// `input_rows` returns the rows of this map that are needed for some rows of the other one. `first_task` is the
    /// index of the task for the first part. The others have to follow it.
    pub fn divide_output(
        &self,
        count: usize,
        first_task: usize,
        input_rows: impl Fn(Range<usize>) -> Range<usize>,
    ) -> Rows {
        let mut parts = vec![Part {
            start: 0,
            is_new_band: true,
        }];
        let (mut band, mut last) = (0, 0);
        // The first row that does not need the bands above a part, and the first that needs the part itself
        let (mut independent, mut dependent) = (0, 0);
        for part in &self.parts[1..] {
            if part.is_new_band {
                while independent < count
                    && input_rows(independent..independent + 1).start < part.start
                {
                    independent += 1;
                }
                if independent >= band + MIN_ROWS_PER_BAND
                    && independent + MIN_ROWS_PER_BAND <= count
                    && input_rows(0..independent).end < self.count
                {
                    parts.push(Part {
                        start: independent,
                        is_new_band: true,
                    });
                    (band, last) = (independent, independent);
                    continue;
                }
            }
            while dependent < count && input_rows(dependent..dependent + 1).end <= part.start {
                dependent += 1;
            }
            if dependent > last && dependent < count {
                parts.push(Part {
                    start: dependent,
                    is_new_band: false,
                });
                last = dependent;
            }
        }
        Rows {
            count,
            parts: parts.into(),
            first_task,
        }
    }

    /// The rows of the parts of each band.
    pub fn bands(&self) -> Vec<Vec<Range<usize>>> {
        let ends = self.parts[1..].iter().map(|part| part.start);
        let mut bands: Vec<Vec<_>> = Vec::new();
        for (part, end) in self.parts.iter().zip(ends.chain([self.count])) {
            if part.is_new_band {
                bands.push(Vec::new());
            }
            let band = bands.last_mut().expect("the first part is a new band");
            band.push(part.start..end);
        }
        bands
    }

    /// The index of the part that has a row.
    fn part(&self, row: usize) -> usize {
        self.parts.partition_point(|part| part.start <= row) - 1
    }

    /// The tasks that compute some of the rows.
    pub fn tasks(&self, rows: Range<usize>) -> Range<usize> {
        if rows.is_empty() {
            return 0..0;
        }
        self.first_task + self.part(rows.start)..self.first_task + self.part(rows.end - 1) + 1
    }

    /// Returns the result that has row `y`, and the index of the row in it.
    pub fn find<'r, T>(&self, results: &'r Inputs<T>, y: usize) -> (&'r T, usize) {
        let part = self.part(y);
        let result = results.get(self.first_task + part);
        (result, y - self.parts[part].start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tasks_get_the_results_of_others() {
        for threads in [1, 2, 8] {
            let mut tasks = Tasks::new(threads);
            for i in 0..100 {
                tasks.add(None, [], move |_| i);
            }
            for i in 0..99 {
                tasks.add(None, [i + 1, i], move |inputs| {
                    1000 * inputs.get(i + 1) + inputs.get(i)
                });
            }
            let expected: Vec<_> = (0..99).map(|i| 1000 * (i + 1) + i).collect();
            assert_eq!(tasks.run(), expected);
        }
    }

    #[test]
    fn output_is_divided_like_the_input() {
        let input = Tasks::<()>::new(2).divide(256);
        let parts = |start| vec![start..start + 32, start + 32..start + 64];
        assert_eq!(input.bands(), [0, 64, 128, 192].map(parts));

        // Each row needs the ones above and below it, so the bands start later and the other parts end earlier.
        let output = input.divide_output(256, 0, |rows| {
            rows.start.saturating_sub(1)..(rows.end + 1).min(256)
        });
        let expected = [
            vec![0..31, 31..65],
            vec![65..95, 95..129],
            vec![129..159, 159..193],
            vec![193..223, 223..256],
        ];
        assert_eq!(output.bands(), expected);
    }

    #[test]
    fn there_can_be_no_tasks() {
        assert_eq!(Tasks::<()>::new(2).run(), []);
    }

    #[test]
    #[should_panic]
    fn panics_do_not_block_other_threads() {
        let mut tasks = Tasks::new(4);
        tasks.add(None, [], |_| panic!("expected"));
        for _ in 0..10 {
            tasks.add(None, [0], |_| ());
        }
        tasks.run();
    }
}
