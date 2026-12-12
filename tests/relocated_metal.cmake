# Exercise an actual shader load after moving both files to a path with spaces.
set(destination "${CMAKE_CURRENT_BINARY_DIR}/relocated metal")
file(MAKE_DIRECTORY "${destination}")
file(COPY "${PROBE}" "${SHADERS}" DESTINATION "${destination}")
get_filename_component(name "${PROBE}" NAME)
execute_process(COMMAND "${destination}/${name}" 17 --verify-only
                WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
                COMMAND_ERROR_IS_FATAL ANY)
