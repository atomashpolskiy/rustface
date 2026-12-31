//! Runs tasks that need the results of other ones, using several threads.

use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;

/// Adjacent tasks compute some of the same rows of earlier layers, so do not make them smaller than this.
const MIN_ROWS_PER_TASK: usize = 8;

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
    missing_inputs: usize,
    /// The tasks that need the result.
    dependents: Vec<usize>,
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

    /// Divide some rows into tasks. These have to be the next ones that are added, one for each of `Rows::split`.
    ///
    /// There are more tasks than threads, as some threads may be slower than others.
    pub fn divide(&self, rows: usize) -> Rows {
        let rows_per_task = match self.threads {
            1 => rows,
            threads => rows.div_ceil(2 * threads).max(MIN_ROWS_PER_TASK),
        };
        Rows {
            count: rows,
            first_task: self.tasks.len(),
            rows_per_task,
        }
    }

    /// Add a task that needs the results of earlier ones, given by their indices.
    pub fn add(
        &mut self,
        inputs: impl IntoIterator<Item = usize>,
        work: impl FnOnce(&Inputs<T>) -> T + Send + 'a,
    ) {
        let index = self.tasks.len();
        let mut missing_inputs = 0;
        for input in inputs {
            self.tasks[input].dependents.push(index);
            missing_inputs += 1;
        }
        self.tasks.push(Task {
            work: Some(Box::new(work)),
            inputs: Vec::new(),
            missing_inputs,
            dependents: Vec::new(),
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
        let dependents = std::mem::take(&mut self.tasks[index].dependents);
        if dependents.is_empty() {
            self.results.push((index, result));
            return;
        }
        let result = Arc::new(result);
        for dependent in dependents {
            let task = &mut self.tasks[dependent];
            task.inputs.push((index, Arc::clone(&result)));
            task.missing_inputs -= 1;
            if task.missing_inputs == 0 {
                self.ready.push(dependent);
            }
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

/// The rows of an image or feature map, which are the results of several tasks.
#[derive(Clone, Copy)]
pub struct Rows {
    count: usize,
    first_task: usize,
    rows_per_task: usize,
}

impl Rows {
    /// The rows that each of the tasks has to compute.
    pub fn split(self) -> impl Iterator<Item = Range<usize>> {
        (0..self.count)
            .step_by(self.rows_per_task)
            .map(move |start| start..(start + self.rows_per_task).min(self.count))
    }

    /// The tasks that compute some of the rows.
    pub fn tasks(&self, rows: Range<usize>) -> Range<usize> {
        self.first_task + rows.start / self.rows_per_task
            ..self.first_task + rows.end.div_ceil(self.rows_per_task)
    }

    /// Returns the result that has row `y`, and the index of the row in it.
    pub fn find<'r, T>(&self, results: &'r Inputs<T>, y: usize) -> (&'r T, usize) {
        let result = results.get(self.first_task + y / self.rows_per_task);
        (result, y % self.rows_per_task)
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
                tasks.add([], move |_| i);
            }
            for i in 0..99 {
                tasks.add([i + 1, i], move |inputs| {
                    1000 * inputs.get(i + 1) + inputs.get(i)
                });
            }
            let expected: Vec<_> = (0..99).map(|i| 1000 * (i + 1) + i).collect();
            assert_eq!(tasks.run(), expected);
        }
    }

    #[test]
    fn there_can_be_no_tasks() {
        assert_eq!(Tasks::<()>::new(2).run(), []);
    }

    #[test]
    #[should_panic]
    fn panics_do_not_block_other_threads() {
        let mut tasks = Tasks::new(4);
        tasks.add([], |_| panic!("expected"));
        for _ in 0..10 {
            tasks.add([0], |_| ());
        }
        tasks.run();
    }
}
