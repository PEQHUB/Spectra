void test_cached_parent_wait_cycle() {
    const auto cache = make_block_model_resolution_cache();
    std::barrier initial_sources(2);
    std::atomic<unsigned> source_calls = 0, failures = 0;
    const ModelSource source = [&](const std::string& model) -> std::optional<std::string> {
        if (source_calls.fetch_add(1) < 2) initial_sources.arrive_and_wait();
        if (model == "cycle/a") return R"({"parent":"cycle/b"})";
        if (model == "cycle/b") return R"({"parent":"cycle/a"})";
        return R"({})";
    };
    const auto resolve = [&](const char* model) {
        try { (void)resolve_block_model_cached(model,source,cache); }
        catch (const std::runtime_error& error) {
            if (std::string(error.what()).find("cycle") != std::string::npos) ++failures;
        }
    };
    std::thread first(resolve,"cycle/a"), second(resolve,"cycle/b");
    first.join(); second.join();
    check(failures == 2,"both cached cycle owners fail instead of waiting forever");
    check(resolve_block_model_cached("healthy",source,cache).elements.empty(),
        "failed cyclic loads release ownership and leave the cache usable");
    for (const char* model : {"cycle/a","cycle/b"}) {
        bool rejected = false;
        try { (void)resolve_block_model_cached(model,source,cache); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected,"cycle retry has no leaked claim or wait edge");
    }
}

void test_completed_model_wait_edge() {
    renderer::asset::ModelResolutionWaitGraph graph;
    std::mutex mutex;
    std::barrier claimed(2), finished(2);
    std::latch waiting(1);
    { std::lock_guard lock(mutex); (void)graph.claim("b"); }
    std::thread first([&] {
        { std::lock_guard lock(mutex); (void)graph.claim("a"); }
        claimed.arrive_and_wait();
        std::unique_ptr<renderer::asset::ModelResolutionWaitGraph::Wait> edge;
        {
            std::lock_guard lock(mutex);
            edge = std::make_unique<renderer::asset::ModelResolutionWaitGraph::Wait>(graph,"b");
        }
        waiting.count_down();
        finished.arrive_and_wait();
        { std::lock_guard lock(mutex); edge.reset(); graph.release("a"); }
    });
    claimed.arrive_and_wait();
    waiting.wait();
    bool accepted = false;
    {
        std::lock_guard lock(mutex);
        graph.release("b");
        // Thread a has been notified for completed b but has not resumed. The
        // former owner may wait for a without creating a live dependency cycle.
        try {
            renderer::asset::ModelResolutionWaitGraph::Wait edge(graph,"a");
            accepted = true;
        } catch (const std::runtime_error&) {}
    }
    finished.arrive_and_wait();
    first.join();
    check(accepted,"completed target cannot leave a false thread dependency cycle");
}
