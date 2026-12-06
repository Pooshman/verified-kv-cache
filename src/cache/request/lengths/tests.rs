use super::*;

#[test]
fn empty_lengths_start_with_zero_usage() {
    let lengths = Lengths::empty(100);

    assert_eq!(lengths.reserved(), 100);
    assert_eq!(lengths.prepared(), 0);
    assert_eq!(lengths.valid(), 0);
}

#[test]
fn prepared_can_grow_within_reservation() {
    let mut lengths = Lengths::empty(100);

    lengths.add_prepared(50).unwrap();
    lengths.add_prepared(20).unwrap();
    assert_eq!(lengths.prepared(), 70)
}

#[test]
fn prepared_cannot_exceed_reservation() {
    let mut lengths = Lengths::empty(100);

    assert_eq!(lengths.add_prepared(200), Err(LengthError::ExceedsReserved));
    assert_eq!(lengths.prepared(), 0)
}

#[test]
fn valid_cannot_exceed_prepared() {
    let mut lengths = Lengths::empty(100);

    assert_eq!(
        lengths.record_completed_prefix(120),
        Err(LengthError::ExceedsPrepared)
    );
    assert_eq!(lengths.valid(), 0)
}

#[test]
fn valid_cannot_shrink() {
    let mut lengths = Lengths::empty(100);

    lengths.add_prepared(20).unwrap();
    lengths.record_completed_prefix(20).unwrap();
    assert_eq!(
        lengths.record_completed_prefix(10),
        Err(LengthError::ShrinksValid)
    );
    assert_eq!(lengths.valid(), 20);
}

#[test]
fn valid_can_grow_within_prepared() {
    let mut lengths = Lengths::empty(100);

    lengths.add_prepared(70).unwrap();
    lengths.record_completed_prefix(30).unwrap();
    lengths.record_completed_prefix(50).unwrap();

    assert_eq!(lengths.valid(), 50);
    assert_eq!(lengths.prepared(), 70);
    assert_eq!(lengths.reserved(), 100);
}

#[test]
fn prepared_growth_detects_overflow() {
    let mut lengths = Lengths::empty(usize::MAX);

    lengths.add_prepared(usize::MAX).unwrap();
    assert_eq!(lengths.add_prepared(1), Err(LengthError::Overflow));
    assert_eq!(lengths.prepared(), usize::MAX);
}
