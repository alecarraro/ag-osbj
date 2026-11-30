/*! \file
    \brief CUDA 12 support: the graph calls CUDA 13 renamed. Delete it, and CMake's CUDA 12 branch, to drop CUDA 12.
*/

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#if CUDART_VERSION < 12040
#error "one_sided_jacobi needs CUDA 12.4 or newer (conditional WHILE graph nodes)"
#endif

namespace jacobi::internal::cuda12_compat {

/// cudaStreamGetCaptureInfo.
inline cudaError_t stream_get_capture_info(
    cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id,
    cudaGraph_t* graph, cudaGraphNode_t const** dependencies,
    cudaGraphEdgeData const** edge_data, std::size_t* count) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(stream, status, id, graph, dependencies, edge_data, count);
#else
    return cudaStreamGetCaptureInfo_v3(stream, status, id, graph, dependencies, edge_data, count);
#endif
}

/// cudaStreamUpdateCaptureDependencies.
inline cudaError_t stream_update_capture_dependencies(
    cudaStream_t stream, cudaGraphNode_t* dependencies,
    cudaGraphEdgeData const* edge_data, std::size_t count, unsigned int flags) {
#if CUDART_VERSION >= 13000
    return cudaStreamUpdateCaptureDependencies(stream, dependencies, edge_data, count, flags);
#else
    return cudaStreamUpdateCaptureDependencies_v2(stream, dependencies, edge_data, count, flags);
#endif
}

/// cudaGraphAddNode.
inline cudaError_t graph_add_node(
    cudaGraphNode_t* node, cudaGraph_t graph, cudaGraphNode_t const* dependencies,
    cudaGraphEdgeData const* edge_data, std::size_t count, cudaGraphNodeParams* params) {
#if CUDART_VERSION >= 13000
    return cudaGraphAddNode(node, graph, dependencies, edge_data, count, params);
#else
    return cudaGraphAddNode_v2(node, graph, dependencies, edge_data, count, params);
#endif
}

/// cudaGraphNodeGetDependentNodes.
inline cudaError_t graph_node_get_dependent_nodes(
    cudaGraphNode_t node, cudaGraphNode_t* dependents, cudaGraphEdgeData* edge_data,
    std::size_t* count) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependentNodes(node, dependents, edge_data, count);
#else
    return cudaGraphNodeGetDependentNodes_v2(node, dependents, edge_data, count);
#endif
}

} // namespace jacobi::internal::cuda12_compat
