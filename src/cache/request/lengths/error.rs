/// Why a length check failed.
#[derive(Debug, PartialEq, Eq)]
pub enum LengthError {
    /// The byte count is too large to add up.
    Overflow,
    /// The bytes go past the valid bytes.
    ExceedsValid,
    /// The bytes go past the prepared bytes.
    ExceedsPrepared,
    /// The bytes go past the reserved bytes.
    ExceedsReserved,
    /// The valid bytes would go down.
    ShrinksValid,
}

impl std::fmt::Display for LengthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LengthError {}
