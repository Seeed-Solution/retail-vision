cmake_minimum_required(VERSION 3.16)
project(vb C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VB_TESTS "Build vb tests and vb_selftest" ON)
option(VB_BUILD_C_API "Build shared C ABI library libvb_algo_c.so" ON)
option(VB_WITH_GST "Build the generic GStreamer frame source" OFF)
option(VB_WITH_JPEG "Snapshot JPEG encoding via libjpeg-turbo" OFF)
option(VB_WITH_TLS "Report OpenSSL availability (MQTT TLS lands with M1.19)" ON)
set(VB_BACKENDS "cpu" CACHE STRING "Semicolon-separated backend list")
set(ORT_ROOT "/opt/onnxruntime" CACHE PATH "ONNX Runtime install root (cpu backend)")

find_package(Threads REQUIRED)

# §6.13.2 (M1.24): vb_algo — installable compute-only static library
# (letterbox, tracker, analyzers incl. plugin loader, wire, post, geom2d).
# No frame sources, no thread pool, no backends, no ORT/GStreamer.
add_library(vb_algo STATIC
    src/letterbox.cpp
    src/json.cpp
    src/wire.cpp
    src/tracker.cpp
    src/analyzers/line_cross.cpp
    src/analyzers/zone.cpp
    src/analyzers/plugin_loader.cpp
    src/geom2d.cpp
    src/post/nms.cpp
    src/post/yolox_decode.cpp
    src/post/yolov8_decode.cpp
    src/post/classify.cpp
    src/post/decoder.cpp
    src/post/ctc_greedy.cpp
    src/post/slot_argmax.cpp
    src/text_match.cpp
    src/analyzers/motion_util.cpp
    src/analyzers/dwell.cpp
    src/analyzers/speed.cpp
    src/analyzers/direction.cpp
    src/analyzers/count_threshold.cpp
    src/analyzers/pose_angle.cpp
    src/analyzers/slot_coverage.cpp
    src/analyzers/temporal_debounce.cpp
    src/analyzers/text_vote.cpp
)
add_library(vb::algo ALIAS vb_algo)
set_target_properties(vb_algo PROPERTIES EXPORT_NAME algo)
target_compile_features(vb_algo PUBLIC cxx_std_17)
target_include_directories(vb_algo PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party>
    $<INSTALL_INTERFACE:include>
    $<INSTALL_INTERFACE:include/vb/third_party>)
target_include_directories(vb_algo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(vb_algo PUBLIC ${CMAKE_DL_LIBS})

# vb_runtime library: frame sources, pool/runtime scheduling, output
# adapters; links the compute-only vb_algo instead of recompiling sources.
add_library(vb_core STATIC
    src/latest_frame.cpp
    src/writer.cpp
    src/stats.cpp
    src/pool.cpp
    src/runtime.cpp
    src/rate_crop.cpp
    src/stage2.cpp
    src/backend_registry.cpp
    src/sources/file_url.cpp
    src/sources/synthetic.cpp
    src/sources/offline_source.cpp
    src/dev_tensor.cpp
    src/snapshot.cpp
    src/out/standalone.cpp
    src/out/event_json.cpp
    src/out/offline_export.cpp
    src/out/jsonl_out.h
    src/out/mqtt_lite.cpp
)
target_include_directories(vb_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(vb_core PUBLIC vb_algo ${CMAKE_DL_LIBS} Threads::Threads)

# §6.10.3: TLS is a compile option (default ON, OpenSSL >= 1.1.1); it backs
# the MQTT TLS transport in src/out/mqtt_lite.cpp and the tls:on|off marker
# in `vb-runtime --version`.
if(VB_WITH_TLS)
    find_package(OpenSSL 1.1.1)
    if(OpenSSL_FOUND)
        target_compile_definitions(vb_core PRIVATE VB_WITH_TLS=1)
        target_link_libraries(vb_core PRIVATE OpenSSL::SSL OpenSSL::Crypto)
        message(STATUS "vb: TLS enabled (OpenSSL ${OPENSSL_VERSION})")
    else()
        message(STATUS "vb: OpenSSL not found, TLS disabled (tls:off)")
    endif()
else()
    message(STATUS "vb: TLS disabled (VB_WITH_TLS=OFF)")
endif()

if(VB_WITH_GST)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GST REQUIRED IMPORTED_TARGET
        gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
    target_sources(vb_core PRIVATE src/sources/gst_source.cpp src/sources/gst_offline_util.cpp)
    target_compile_definitions(vb_core PRIVATE VB_WITH_GST=1)
    target_link_libraries(vb_core PRIVATE PkgConfig::GST)
    message(STATUS "vb: GStreamer frame source enabled")
endif()

if(VB_WITH_JPEG)
    find_path(TURBOJPEG_INCLUDE_DIR turbojpeg.h REQUIRED)
    find_library(TURBOJPEG_LIB turbojpeg REQUIRED)
    # PUBLIC, not PRIVATE: "this build can encode snapshots" is a property of
    # the library that consumers must be able to branch on (test_control does).
    target_compile_definitions(vb_core PUBLIC VB_HAVE_JPEG=1)
    target_include_directories(vb_core PRIVATE ${TURBOJPEG_INCLUDE_DIR})
    # Private link so the definition above reaches snapshot.cpp.
    target_sources(vb_core PRIVATE src/snapshot.cpp)
    set_source_files_properties(src/snapshot.cpp PROPERTIES SKIP_LINT ON)
    get_target_property(_vb_core_srcs vb_core SOURCES)
    list(REMOVE_DUPLICATES _vb_core_srcs)
    set_target_properties(vb_core PROPERTIES SOURCES "${_vb_core_srcs}")
    target_link_libraries(vb_core PRIVATE ${TURBOJPEG_LIB})
    message(STATUS "vb: snapshot JPEG enabled (turbojpeg: ${TURBOJPEG_LIB})")
else()
    message(STATUS "vb: snapshot JPEG disabled (VB_WITH_JPEG=OFF)")
endif()

add_executable(vb-runtime src/main.cpp)
target_link_libraries(vb-runtime PRIVATE vb_core)
if(VB_WITH_TLS AND OpenSSL_FOUND)
    target_compile_definitions(vb-runtime PRIVATE VB_WITH_TLS=1)
endif()

# ---- vb_algo install/export (spec BASE-1 §6.13.2, M1.24) ----
#
# Only the algorithm-facing headers are installed. `runtime.h` stays internal:
# it includes src/dev_tensor.h, which is not installed, so shipping it would
# publish a header that cannot be included on its own (§5.5.3 c — embedding in
# C++ means vb_algo, not the runtime).
set(VB_INSTALL_HEADERS
    include/vb/analyzer.h
    include/vb/backend.h          # pulled in by decoder.h
    include/vb/decoder.h
    include/vb/geom2d.h
    include/vb/json.h
    include/vb/letterbox.h
    include/vb/post.h
    include/vb/tracker.h
    include/vb/types.h
    include/vb/text_match.h
    include/vb/vb_analyzer_abi.h
    include/vb/vb_c_api.h
    include/vb/wire.h
)
include(CMakePackageConfigHelpers)

# The package version is read from the same place `vb-runtime --version` and
# hello.runtime_version come from (include/vb/runtime.h), so an embedder can
# pin a version that matches the binary it talks to instead of a number typed
# into this file.
file(STRINGS include/vb/runtime.h _vb_runtime_version_line
     REGEX "constexpr const char\\* runtime_version")
if(NOT _vb_runtime_version_line MATCHES "\"([0-9]+\\.[0-9]+\\.[0-9]+)\"")
    message(FATAL_ERROR "vb: cannot read the version from include/vb/runtime.h")
endif()
set(VB_VERSION "${CMAKE_MATCH_1}")

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/vbConfigVersion.cmake
    VERSION ${VB_VERSION}
    # Same major.minor, as between vb-runtime and vision_base (§6.14.1);
    # patch may differ.
    COMPATIBILITY SameMinorVersion)

install(TARGETS vb_algo EXPORT vbTargets ARCHIVE DESTINATION lib)
if(VB_BUILD_C_API)
    set_target_properties(vb_algo PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(vb_algo_c SHARED src/c_api.cpp)
    target_include_directories(vb_algo_c
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(vb_algo_c PRIVATE vb_algo)
    if(UNIX AND NOT APPLE)
        set(_vb_c_map "${CMAKE_CURRENT_SOURCE_DIR}/src/vb_algo_c.map")
        target_link_options(vb_algo_c PRIVATE
            "-Wl,--exclude-libs,ALL"
            "-Wl,--version-script=${_vb_c_map}")
        set_target_properties(vb_algo_c PROPERTIES LINK_DEPENDS "${_vb_c_map}")
    endif()
    set_target_properties(vb_algo_c PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        SOVERSION 1
        VERSION ${VB_VERSION})
    install(TARGETS vb_algo_c LIBRARY DESTINATION lib)
endif()
install(FILES ${VB_INSTALL_HEADERS} DESTINATION include/vb)
install(FILES third_party/nlohmann/json.hpp DESTINATION include/vb/third_party/nlohmann)
install(EXPORT vbTargets NAMESPACE vb:: DESTINATION lib/cmake/vb)
configure_package_config_file(cmake/vbConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/vbConfig.cmake INSTALL_DESTINATION lib/cmake/vb)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/vbConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/vbConfigVersion.cmake
    DESTINATION lib/cmake/vb)
message(STATUS "vb: vb_algo package version ${VB_VERSION}")


# Tests must be enabled before the backend subdirectories add theirs.
if(VB_TESTS)
    enable_testing()
endif()

# Platform inference adapters live in backends/<p>/; core code never branches
# on backend names (spec BASE-1 §5.2.3). Backend sources not present yet are
# skipped so the skeleton builds standalone (M1.3).
foreach(_backend IN LISTS VB_BACKENDS)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/backends/${_backend}")
        add_subdirectory("backends/${_backend}")
        message(STATUS "vb: backend ${_backend} enabled")
    else()
        message(STATUS "vb: backend ${_backend} sources absent, skipping")
    endif()
endforeach()

# The CPU adapter is an optional stage2 provider. Wire it once, after all
# backend subdirectories have declared their targets, so vb_core's runtime
# factory can use it without making the child consume vb-runtime directly.
if(TARGET vb_cpu)
    target_compile_definitions(vb_core PRIVATE VB_HAVE_CPU_BACKEND=1)
    target_link_libraries(vb_core PRIVATE vb_cpu)
    # Static registration has no referenced symbol: retain its OBJECT files
    # directly in the executable instead of relying on archive extraction.
    target_link_libraries(vb-runtime PRIVATE vb_cpu)
endif()

if(VB_TESTS)
    enable_testing()

    add_executable(vb_selftest tests/selftest.cpp)
    target_link_libraries(vb_selftest PRIVATE vb_core)

    add_executable(test_pool tests/test_pool.cpp)
    target_link_libraries(test_pool PRIVATE vb_core)
    add_test(NAME pool COMMAND test_pool)

    add_executable(synthetic_backend tests/synthetic_backend.cpp)
    target_link_libraries(synthetic_backend PRIVATE vb_core)
    add_test(NAME synthetic_backend COMMAND synthetic_backend)

    add_executable(test_control tests/test_control.cpp)
    target_link_libraries(test_control PRIVATE vb_core)
    add_test(NAME control COMMAND test_control)

    add_executable(test_wire tests/test_wire.cpp)
    target_link_libraries(test_wire PRIVATE vb_core)
    add_test(NAME wire COMMAND test_wire ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb)

    add_executable(test_dev_tensor tests/test_dev_tensor.cpp)
    target_link_libraries(test_dev_tensor PRIVATE vb_core)
    add_test(NAME dev_tensor COMMAND test_dev_tensor
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb
        $<TARGET_FILE:vb-runtime>)

    add_executable(test_runtime_config tests/test_runtime_config.cpp)
    target_link_libraries(test_runtime_config PRIVATE vb_core)
    add_test(NAME runtime_config COMMAND test_runtime_config)

    add_executable(vb_wire_gen tools/vb_wire_gen.cpp)
    target_link_libraries(vb_wire_gen PRIVATE vb_core)

    add_executable(test_tracker tests/test_tracker.cpp)
    target_link_libraries(test_tracker PRIVATE vb_core)
    add_test(NAME tracker COMMAND test_tracker
        ${CMAKE_CURRENT_SOURCE_DIR}/../../core-py/retail_core/tests/fixtures/tracker_sequence.json
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/tracker_generic.json)

    add_executable(test_analyzers tests/test_analyzers.cpp)
    target_link_libraries(test_analyzers PRIVATE vb_core)

    add_executable(test_motion tests/test_motion.cpp)
    target_link_libraries(test_motion PRIVATE vb_core)
    add_test(NAME motion COMMAND test_motion
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/analyzers)

    add_executable(test_count_pose tests/test_count_pose.cpp)
    target_link_libraries(test_count_pose PRIVATE vb_core)
    add_test(NAME count_pose COMMAND test_count_pose
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/analyzers)

    add_executable(test_out tests/test_out.cpp)
    target_link_libraries(test_out PRIVATE vb_core)
    add_test(NAME out COMMAND test_out)

    add_executable(test_offline tests/test_offline.cpp)
    target_link_libraries(test_offline PRIVATE vb_core)
    if(TARGET vb_cpu)
        target_link_libraries(test_offline PRIVATE vb_cpu)
        target_compile_definitions(test_offline PRIVATE VB_HAVE_CPU_BACKEND=1)
        if(TARGET vb_cpu_const_onnx)
            add_dependencies(test_offline vb_cpu_const_onnx)
        endif()
    endif()
    if(TARGET vb_hailo)
        target_link_libraries(test_offline PRIVATE vb_hailo)
        target_compile_definitions(test_offline PRIVATE VB_TEST_HAS_HAILO=1 $<$<BOOL:${VB_HAILO_STUB}>:VB_TEST_HAILO_STUB=1>)
    endif()
    if(VB_WITH_GST)
        target_compile_definitions(test_offline PRIVATE VB_WITH_GST=1)
        target_link_libraries(test_offline PRIVATE PkgConfig::GST)
    endif()
    add_test(NAME offline COMMAND test_offline $<TARGET_FILE:vb-runtime> ${CMAKE_CURRENT_BINARY_DIR}/const.onnx)

    add_executable(test_runtime tests/test_runtime.cpp)
    target_link_libraries(test_runtime PRIVATE vb_core)
    if(VB_WITH_JPEG)
        target_include_directories(test_runtime PRIVATE ${TURBOJPEG_INCLUDE_DIR})
        target_link_libraries(test_runtime PRIVATE ${TURBOJPEG_LIB})
    endif()
    add_test(NAME runtime COMMAND test_runtime
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb)

    add_executable(test_sources tests/test_sources.cpp)
    target_link_libraries(test_sources PRIVATE vb_core)
    add_test(NAME sources COMMAND test_sources
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb)

    add_executable(test_file_url tests/test_file_url.cpp)
    target_link_libraries(test_file_url PRIVATE vb_core)
    add_test(NAME file_url COMMAND test_file_url)

    add_executable(test_demux_bridge tests/test_demux_bridge.cpp)
    target_link_libraries(test_demux_bridge PRIVATE vb_core)
    add_test(NAME demux_bridge COMMAND test_demux_bridge)

    if(VB_WITH_GST)
        add_executable(test_gst_demux_bridge tests/test_gst_demux_bridge.cpp)
        target_link_libraries(test_gst_demux_bridge PRIVATE vb_core PkgConfig::GST)
        add_test(NAME gst_demux_bridge COMMAND test_gst_demux_bridge)

        # Compiles the real Jetson and Rockchip sources against stand-in decoder
        # elements, so their pipelines are covered without the hardware.
        pkg_check_modules(GST_ALLOC_TEST REQUIRED IMPORTED_TARGET gstreamer-allocators-1.0)
        add_executable(test_gst_parser_config tests/test_gst_parser_config.cpp
            backends/trt/trt_source.cpp backends/rknn/mpp_source.cpp)
        target_include_directories(test_gst_parser_config PRIVATE backends/trt backends/rknn)
        target_link_libraries(test_gst_parser_config PRIVATE
            vb_core PkgConfig::GST PkgConfig::GST_ALLOC_TEST)
        add_test(NAME gst_parser_config COMMAND test_gst_parser_config)

        add_executable(test_file_source tests/test_file_source.cpp)
        target_link_libraries(test_file_source PRIVATE vb_core PkgConfig::GST)
        add_test(NAME file_source COMMAND test_file_source)
        set_tests_properties(file_source PROPERTIES TIMEOUT 240)
    endif()


    add_executable(test_decoder tests/test_decoder.cpp)
    target_link_libraries(test_decoder PRIVATE vb_core)
    add_test(NAME decoder COMMAND test_decoder
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb)

    add_executable(test_text_vote tests/test_text_vote.cpp)
    target_link_libraries(test_text_vote PRIVATE vb_core)
    add_test(NAME text_vote COMMAND test_text_vote)
    add_test(NAME text_match_fixture COMMAND vb_selftest textmatch
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/text_match_case1.json)
    foreach(ctc_case ctc_case1 ctc_case2 ctc_case3)
        add_test(NAME ${ctc_case} COMMAND vb_selftest ctc
            ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/${ctc_case}.json)
    endforeach()
    add_test(NAME text_match_cn_fixture COMMAND vb_selftest textmatch
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/text_match_cn.json)
    add_test(NAME text_match_de_fixture COMMAND vb_selftest textmatch
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/text_match_de.json)

    add_executable(test_class_groups tests/test_class_groups.cpp)
    target_link_libraries(test_class_groups PRIVATE vb_algo)
    add_test(NAME class_groups COMMAND test_class_groups)

    add_executable(test_trt_plan_header tests/test_trt_plan_header.cpp)
    target_include_directories(test_trt_plan_header PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/backends/trt)
    target_link_libraries(test_trt_plan_header PRIVATE vb_core)
    add_test(NAME trt_plan_header COMMAND test_trt_plan_header)

    add_executable(test_stage2 tests/test_stage2.cpp)
    target_link_libraries(test_stage2 PRIVATE vb_core)
    add_test(NAME stage2 COMMAND test_stage2)
    add_executable(test_slot_argmax tests/test_slot_argmax.cpp)
    target_link_libraries(test_slot_argmax PRIVATE vb_core)
    add_test(NAME slot_argmax COMMAND test_slot_argmax)
    add_executable(test_stage2_runtime tests/test_stage2_runtime.cpp)
    target_link_libraries(test_stage2_runtime PRIVATE vb_core)
    add_test(NAME stage2_runtime COMMAND test_stage2_runtime)
    set_tests_properties(stage2_runtime PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 10)

    add_executable(test_rate_crop tests/test_rate_crop.cpp)
    target_link_libraries(test_rate_crop PRIVATE vb_core)
    add_test(NAME rate_crop COMMAND test_rate_crop)

    add_library(count_plugin MODULE tests/plugins/count_plugin.c)
    set_target_properties(count_plugin PROPERTIES PREFIX "" SUFFIX ".so")
    target_include_directories(count_plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    add_library(count_plugin_bad MODULE tests/plugins/count_plugin.c)
    set_target_properties(count_plugin_bad PROPERTIES PREFIX "" SUFFIX ".so")
    target_include_directories(count_plugin_bad PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(count_plugin_bad PRIVATE VB_TEST_BAD_ABI=1)

    add_test(NAME analyzers COMMAND test_analyzers
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/analyzers
        $<TARGET_FILE:count_plugin>
        $<TARGET_FILE:count_plugin_bad>)

    add_executable(test_slot tests/test_slot.cpp)
    target_link_libraries(test_slot PRIVATE vb_algo)
    add_test(NAME slot COMMAND test_slot
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/analyzers)

    add_executable(test_temporal_debounce tests/test_temporal_debounce.cpp)
    target_link_libraries(test_temporal_debounce PRIVATE vb_algo)
    add_test(NAME temporal_debounce COMMAND test_temporal_debounce
        ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/analyzers)

    if(VB_BUILD_C_API)
        add_executable(test_c_api tests/test_c_api.cpp)
        target_include_directories(test_c_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_link_libraries(test_c_api PRIVATE vb_algo_c)
        add_test(NAME c_api COMMAND test_c_api
            ${CMAKE_CURRENT_SOURCE_DIR}/../../contracts/fixtures/vb/analyzers)
    endif()
endif()
