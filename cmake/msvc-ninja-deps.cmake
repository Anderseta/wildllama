# Ninja matches /showIncludes byte for byte. Older CMake versions can decode
# localized MSVC output in the wrong code page. Probe the compiler used here.
function(wildllama_detect_ninja_include_prefix)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR NOT CMAKE_GENERATOR MATCHES "^Ninja")
        return()
    endif()

    set(dir "${CMAKE_BINARY_DIR}/showincludes-probe")
    file(MAKE_DIRECTORY "${dir}")
    file(WRITE "${dir}/probe.h" "")
    file(WRITE "${dir}/probe.cpp" "#include \"probe.h\"\n")
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /nologo /utf-8 /showIncludes /EP /TP "${dir}/probe.cpp"
        WORKING_DIRECTORY "${dir}" RESULT_VARIABLE status
        OUTPUT_VARIABLE output ERROR_VARIABLE errors ENCODING NONE)
    file(TO_NATIVE_PATH "${dir}/probe.h" header)
    set(report "${errors}${output}")
    string(FIND "${report}" "${header}" end)
    if(NOT status EQUAL 0 OR end LESS 0)
        message(FATAL_ERROR "Cannot detect MSVC /showIncludes prefix for Ninja")
    endif()
    string(SUBSTRING "${report}" 0 ${end} lines)
    string(REPLACE "\r" "" lines "${lines}")
    string(REPLACE "\n" ";" lines "${lines}")
    list(GET lines -1 prefix)
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "${prefix}" PARENT_SCOPE)
endfunction()
