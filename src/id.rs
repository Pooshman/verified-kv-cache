pub(crate) fn next_id(counter: &mut u64) -> Option<u64> {
    let id = *counter;
    *counter = id.checked_add(1)?;
    Some(id)
}
