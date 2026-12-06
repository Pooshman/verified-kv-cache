#[derive(Debug, PartialEq, Eq)]
pub enum LengthError {
    Overflow,
    ExceedsValid,
    ExceedsPrepared,
    ExceedsReserved,
    ShrinksValid,
}
