#pragma once

#include "scene/section_proxy_store.h"
#include "section_compile_journal.h"

namespace renderer::scene_async {

renderer::scene::SectionProxyStagingResult stage_compiled_section_proxies(
    SectionCompileJournal& journal, renderer::scene::SectionProxyStore& store,
    std::vector<renderer::scene::SectionProxyStagingRequest> requests,
    std::mutex* authority_mutex = nullptr);

renderer::scene::SectionProxyPublicationResult publish_compiled_section_proxies(
    SectionCompileJournal& journal, renderer::scene::SectionProxyStore& store,
    std::vector<renderer::scene::NativeSectionProxySlot>& ready,
    std::size_t capacity, renderer::scene::SectionProxySlotDestroyer destroy,
    std::mutex* authority_mutex = nullptr);

renderer::scene::SectionProxyRetireResult retire_resolved_section_proxy(
    SectionCompileJournal& journal, renderer::scene::SectionProxyStore& store,
    SectionCompilePublicationToken token, std::string_view dimension,
    std::string_view section_key, std::mutex* authority_mutex = nullptr);

}  // namespace renderer::scene_async
