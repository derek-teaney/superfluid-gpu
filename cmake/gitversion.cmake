# Writes gitversion.h with the git commit of the source tree, and "-dirty"
# when tracked files have uncommitted changes. Run at every build (the
# gitversion target in the top-level CMakeLists.txt), so the version printed
# by SuperPions is never older than the source it was built from. The file is
# rewritten only when the version changes, so an unchanged version triggers
# no recompilation.
#
#   cmake -DSOURCE_DIR=<source tree> -DOUTPUT=<gitversion.h> -P gitversion.cmake
execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY ${SOURCE_DIR}
    OUTPUT_VARIABLE GIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT GIT_HASH)
    set(GIT_HASH "unknown")
else()
    execute_process(
        COMMAND git diff --quiet HEAD
        WORKING_DIRECTORY ${SOURCE_DIR}
        RESULT_VARIABLE GIT_DIRTY
    )
    if(GIT_DIRTY)
        set(GIT_HASH "${GIT_HASH}-dirty")
    endif()
endif()

set(CONTENT
    "#ifndef GITVERSION_H\n#define GITVERSION_H\nconst char *gitversion = \"${GIT_HASH}\";\n#endif\n")
set(OLD "")
if(EXISTS ${OUTPUT})
    file(READ ${OUTPUT} OLD)
endif()
if(NOT OLD STREQUAL CONTENT)
    file(WRITE ${OUTPUT} "${CONTENT}")
endif()
