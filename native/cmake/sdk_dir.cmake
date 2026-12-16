# radser2_sdk_dir(<NAME>_DIR <ENV> <subdir> <marker> <doc>): sets the cache
# path <NAME>_DIR and <NAME>_ROOT, its absolute form, for an SDK found by path
# and never copied into or committed to the repository. The default is the environment
# variable <ENV>, else <repo>/.tmp/sdk/<subdir>, else, in a worktree, the main
# checkout's .tmp/sdk/<subdir>. A cached directory without <marker> (a file
# under the SDK root) is replaced by the default when that has it, so a build
# directory configured before the SDK was found picks it up.
function(radser2_sdk_dir var env subdir marker doc)
    if(NOT "$ENV{${env}}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{${env}}" default_dir)
    else()
        set(default_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../.tmp/sdk/${subdir}")
        if(NOT EXISTS "${default_dir}/${marker}")
            execute_process(
                COMMAND git rev-parse --path-format=absolute --git-common-dir
                WORKING_DIRECTORY "${CMAKE_CURRENT_FUNCTION_LIST_DIR}"
                OUTPUT_VARIABLE git_common_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
            if(git_common_dir)
                get_filename_component(checkout "${git_common_dir}" DIRECTORY)
                set(default_dir "${checkout}/.tmp/sdk/${subdir}")
            endif()
        endif()
    endif()
    set(${var} "${default_dir}" CACHE PATH "${doc}")
    if(NOT EXISTS "$CACHE{${var}}/${marker}" AND EXISTS "${default_dir}/${marker}")
        set(${var} "${default_dir}" CACHE PATH "${doc}" FORCE)
    endif()
    set(root "$CACHE{${var}}")
    cmake_path(ABSOLUTE_PATH root NORMALIZE)
    string(REGEX REPLACE "_DIR$" "_ROOT" root_var "${var}")
    set(${root_var} "${root}" PARENT_SCOPE)
endfunction()
