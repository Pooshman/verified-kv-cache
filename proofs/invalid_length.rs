#[flux::sig(fn(capacity: usize{capacity < 1048576}) -> usize{v: v <= capacity})]
pub fn wrong_length(capacity: usize) -> usize {
    capacity + 1
}
