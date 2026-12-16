std::size_t SectionCompileJournal::rearm_all(const std::function<void()>& invalidate_work) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t changed = 0;
    for (auto& [identity, entry] : entries_) {
        (void)identity;
        // Only a world change rearms everything, and it retires every
        // resident section.
        if (entry.state == State::debt) {
            if (entry.resident) {
                remove_debt_indexes_locked(entry);
                entry.resident = false;
                add_debt_indexes_locked(entry);
            }
            continue;
        }
        entry.resident = false;
        if (entry.state == State::in_flight) --in_flight_count_;
        else if (entry.state == State::retry_wait) {
            --retry_wait_count_; retry_wait_identities_.erase(entry.desired.identity_key);
        } else if (entry.state == State::satisfied) --satisfied_count_;
        else if (entry.state == State::resolved_no_surface) --resolved_no_surface_count_;
        else --blocked_count_;
        entry.state = State::debt;
        entry.revision = next_nonzero(next_revision_);
        entry.claim_id = 0;
        entry.debt_ticket = next_nonzero(next_debt_ticket_);
        ++debt_count_;
        add_debt_indexes_locked(entry);
        ++changed;
    }
    if (invalidate_work) invalidate_work();
    return changed;
}

void SectionCompileJournal::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    tombstone_sequence_by_key_.clear();
    debt_by_age_.clear();
    debt_columns_.clear();
    debt_column_index_.clear();
    retry_wait_identities_.clear();
    metadata_bytes_ = 0;
    debt_count_ = 0;
    in_flight_count_ = 0;
    retry_wait_count_ = 0;
    satisfied_count_ = 0;
    resolved_no_surface_count_ = 0;
    blocked_count_ = 0;
}

