/**
 * @file molecule_utils_cuda.cu
 * @brief CUDA implementation for GPU-accelerated molecule utilities
 * 
 * This file implements CUDA kernels and host functions for parallel
 * molecule handling, atom feature extraction, and graph representation.
 */

#include "molecule_utils_cuda.h"
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace molecule_generation {
namespace cuda {

// ============================================================================
// CUDA Kernel Implementations
// ============================================================================

__global__ void ExtractAtomPropertiesKernel(
    DeviceAtomProperties* atom_props,
    const int* atomic_nums,
    const int* charges,
    const int* degrees,
    const int* implicit_hs,
    const int* isotopes,
    const double* masses,
    const int* valences,
    const int* spin_mults,
    const bool* aromatics,
    const bool* in_rings,
    const int* ring_data,  // Flattened: [num_atoms * 13]
    int num_atoms
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_atoms) return;
    
    DeviceAtomProperties& props = atom_props[idx];
    
    props.atomic_num = atomic_nums[idx];
    props.formal_charge = charges[idx];
    props.explicit_degree = degrees[idx];
    props.implicit_h_count = implicit_hs[idx];
    props.isotope = isotopes[idx];
    props.atomic_mass = masses[idx];
    props.total_valence = valences[idx];
    props.spin_multiplicity = spin_mults[idx];
    props.is_aromatic = aromatics[idx];
    props.in_ring = in_rings[idx];
    
    // Copy ring size data (13 values for ring sizes 3-15)
    for (int i = 0; i < 13; ++i) {
        props.ring_sizes[i] = ring_data[idx * 13 + i];
    }
}

__global__ void ComputeNodeFeaturesKernel(
    float* output_features,
    const DeviceAtomProperties* atom_props,
    const FeaturizerConfig config,
    int num_atoms,
    int num_features
) {
    int atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= num_atoms) return;
    
    const DeviceAtomProperties& props = atom_props[atom_idx];
    float* features = output_features + atom_idx * num_features;
    
    int feat_idx = 0;
    
    // Feature 1: Atomic number (normalized)
    features[feat_idx++] = static_cast<float>(props.atomic_num) / 100.0f;
    
    // Feature 2: Formal charge (normalized)
    features[feat_idx++] = static_cast<float>(props.formal_charge) / 10.0f;
    
    // Feature 3: Degree (one-hot or scalar)
    if (config.encode_degree_onehot) {
        int degree_range = config.max_degree - config.min_degree + 1;
        int degree_idx = props.explicit_degree - config.min_degree + 1;  // +1 for unknown
        for (int i = 0; i <= degree_range; ++i) {
            features[feat_idx++] = (i == degree_idx) ? 1.0f : 0.0f;
        }
    } else {
        features[feat_idx++] = static_cast<float>(props.explicit_degree);
    }
    
    // Feature 4: Charge (one-hot or scalar)
    if (config.encode_charge_onehot) {
        int charge_range = config.max_charge - config.min_charge + 1;
        int charge_idx = props.formal_charge - config.min_charge + 1;  // +1 for unknown
        for (int i = 0; i <= charge_range; ++i) {
            features[feat_idx++] = (i == charge_idx) ? 1.0f : 0.0f;
        }
    } else {
        features[feat_idx++] = static_cast<float>(props.formal_charge);
    }
    
    // Feature 5: Radical electrons (from spin multiplicity)
    int num_radical = (props.spin_multiplicity > 1) ? (props.spin_multiplicity - 1) : 0;
    if (config.encode_radical_onehot) {
        int radical_range = config.max_radical - config.min_radical + 1;
        int radical_idx = num_radical - config.min_radical + 1;
        for (int i = 0; i <= radical_range; ++i) {
            features[feat_idx++] = (i == radical_idx) ? 1.0f : 0.0f;
        }
    } else {
        features[feat_idx++] = static_cast<float>(num_radical);
    }
    
    // Feature 6: Isotope
    features[feat_idx++] = static_cast<float>(props.isotope);
    
    // Feature 7: Atomic mass (normalized)
    features[feat_idx++] = static_cast<float>(props.atomic_mass) / 200.0f;
    
    // Feature 8: Total valence
    features[feat_idx++] = static_cast<float>(props.total_valence);
    
    // Feature 9: Implicit hydrogens
    features[feat_idx++] = static_cast<float>(props.implicit_h_count);
    
    // Feature 10: Is aromatic (boolean)
    features[feat_idx++] = props.is_aromatic ? 1.0f : 0.0f;
    
    // Feature 11: In ring (boolean)
    features[feat_idx++] = props.in_ring ? 1.0f : 0.0f;
    
    // Feature 12+: Ring sizes (if enabled)
    if (config.encode_ring_sizes) {
        for (int ring_size = FeaturizerConfig::MIN_RING_SIZE; 
             ring_size < FeaturizerConfig::MAX_RING_SIZE; ++ring_size) {
            int ring_idx = ring_size - FeaturizerConfig::MIN_RING_SIZE;
            features[feat_idx++] = (props.ring_sizes[ring_idx] > 0) ? 1.0f : 0.0f;
        }
    }
}

__global__ void BuildAdjacencyListsKernel(
    int** adj_lists,
    const DeviceBondInfo* bonds,
    int num_bonds,
    int* edge_counts
) {
    int bond_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bond_idx >= num_bonds) return;
    
    const DeviceBondInfo& bond = bonds[bond_idx];
    if (bond.bond_type < 0 || bond.bond_type >= 3) return;
    
    // Atomically increment edge count and get position
    int pos = atomicAdd(&edge_counts[bond.bond_type], 1);
    
    // Store edge (both directions for undirected graph)
    int* adj_list = adj_lists[bond.bond_type];
    adj_list[pos * 2] = bond.begin_atom_idx;
    adj_list[pos * 2 + 1] = bond.end_atom_idx;
}

__global__ void NormalizeFeaturesKernel(
    float* features,
    int num_atoms,
    int num_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = num_atoms * num_features;
    if (idx >= total_elements) return;
    
    // Simple clipping to [0, 1] range
    float val = features[idx];
    features[idx] = fminf(fmaxf(val, 0.0f), 1.0f);
}

// ============================================================================
// Host-side Utility Function Implementations
// ============================================================================

cudaError_t AllocateDeviceGraph(
    DeviceMolecularGraph& graph,
    int num_atoms,
    int num_bonds,
    int num_features
) {
    graph.num_atoms = num_atoms;
    graph.num_bonds = num_bonds;
    graph.num_features = num_features;
    
    // Allocate atom properties
    CUDA_CHECK(cudaMalloc(&graph.atom_properties, 
                          num_atoms * sizeof(DeviceAtomProperties)));
    
    // Allocate node features
    CUDA_CHECK(cudaMalloc(&graph.node_features, 
                          num_atoms * num_features * sizeof(float)));
    
    // Estimate maximum edges per bond type (conservative: all bonds could be same type)
    int max_edges = num_bonds;
    
    // Allocate adjacency lists for each bond type
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaMalloc(&graph.adjacency_lists[i], 
                              max_edges * 2 * sizeof(int)));
        graph.num_edges[i] = 0;
    }
    
    return cudaSuccess;
}

void FreeDeviceGraph(DeviceMolecularGraph& graph) {
    if (graph.atom_properties != nullptr) {
        cudaFree(graph.atom_properties);
        graph.atom_properties = nullptr;
    }
    
    if (graph.node_features != nullptr) {
        cudaFree(graph.node_features);
        graph.node_features = nullptr;
    }
    
    for (int i = 0; i < 3; ++i) {
        if (graph.adjacency_lists[i] != nullptr) {
            cudaFree(graph.adjacency_lists[i]);
            graph.adjacency_lists[i] = nullptr;
        }
    }
}

void CopyAtomPropertiesToDevice(
    DeviceAtomProperties* device_props,
    const std::vector<DeviceAtomProperties>& host_props
) {
    int num_atoms = static_cast<int>(host_props.size());
    CUDA_CHECK(cudaMemcpy(device_props, host_props.data(),
                          num_atoms * sizeof(DeviceAtomProperties),
                          cudaMemcpyHostToDevice));
}

void CopyNodeFeaturesFromDevice(
    std::vector<float>& host_features,
    const float* device_features,
    int num_atoms,
    int num_features
) {
    host_features.resize(num_atoms * num_features);
    CUDA_CHECK(cudaMemcpy(host_features.data(), device_features,
                          num_atoms * num_features * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CopyAdjacencyListsFromDevice(
    std::vector<std::vector<std::pair<int, int>>>& host_adj_lists,
    int** device_adj_lists,
    const int* device_edge_counts,
    int num_edge_types
) {
    host_adj_lists.resize(num_edge_types);
    
    // First copy edge counts from device to host
    int* host_edge_counts = new int[num_edge_types];
    CUDA_CHECK(cudaMemcpy(host_edge_counts, device_edge_counts,
                          num_edge_types * sizeof(int),
                          cudaMemcpyDeviceToHost));
    
    for (int i = 0; i < num_edge_types; ++i) {
        int num_edges = host_edge_counts[i];
        host_adj_lists[i].resize(num_edges);
        
        if (num_edges > 0) {
            // Copy adjacency list from device
            int* host_adj = new int[num_edges * 2];
            CUDA_CHECK(cudaMemcpy(host_adj, device_adj_lists[i],
                                  num_edges * 2 * sizeof(int),
                                  cudaMemcpyDeviceToHost));
            
            // Convert to pair format
            for (int j = 0; j < num_edges; ++j) {
                host_adj_lists[i][j] = std::make_pair(host_adj[j * 2], host_adj[j * 2 + 1]);
            }
            
            delete[] host_adj;
        }
    }
    
    delete[] host_edge_counts;
}

void RunGPUPipeline(
    const std::vector<DeviceAtomProperties>& atom_props,
    const std::vector<DeviceBondInfo>& bonds,
    const FeaturizerConfig& config,
    std::vector<float>& out_features,
    std::vector<std::vector<std::pair<int, int>>>& out_adj_lists
) {
    int num_atoms = static_cast<int>(atom_props.size());
    int num_bonds = static_cast<int>(bonds.size());
    
    // Calculate number of features based on configuration
    int num_features = 11;  // Base features
    if (config.encode_degree_onehot) {
        num_features += config.max_degree - config.min_degree + 1;
    } else {
        num_features += 1;
    }
    if (config.encode_charge_onehot) {
        num_features += config.max_charge - config.min_charge + 1;
    } else {
        num_features += 1;
    }
    if (config.encode_radical_onehot) {
        num_features += config.max_radical - config.min_radical + 1;
    } else {
        num_features += 1;
    }
    if (config.encode_ring_sizes) {
        num_features += FeaturizerConfig::MAX_RING_SIZE - FeaturizerConfig::MIN_RING_SIZE;
    }
    
    // Allocate device memory
    DeviceMolecularGraph dev_graph;
    AllocateDeviceGraph(dev_graph, num_atoms, num_bonds, num_features);
    
    // Copy atom properties to device
    CopyAtomPropertiesToDevice(dev_graph.atom_properties, atom_props);
    
    // Copy bonds to device
    DeviceBondInfo* dev_bonds;
    CUDA_CHECK(cudaMalloc(&dev_bonds, num_bonds * sizeof(DeviceBondInfo)));
    CUDA_CHECK(cudaMemcpy(dev_bonds, bonds.data(),
                          num_bonds * sizeof(DeviceBondInfo),
                          cudaMemcpyHostToDevice));
    
    // Allocate and zero edge counts
    int* dev_edge_counts;
    CUDA_CHECK(cudaMalloc(&dev_edge_counts, 3 * sizeof(int)));
    int zero_counts[3] = {0, 0, 0};
    CUDA_CHECK(cudaMemcpy(dev_edge_counts, zero_counts,
                          3 * sizeof(int), cudaMemcpyHostToDevice));
    
    // Launch kernels
    int threads_per_block = 256;
    int blocks_atoms = (num_atoms + threads_per_block - 1) / threads_per_block;
    int blocks_bonds = (num_bonds + threads_per_block - 1) / threads_per_block;
    
    // Extract atom properties (already done on host, skip kernel)
    
    // Compute node features
    ComputeNodeFeaturesKernel<<<blocks_atoms, threads_per_block>>>(
        dev_graph.node_features,
        dev_graph.atom_properties,
        config,
        num_atoms,
        num_features
    );
    CUDA_CHECK(cudaGetLastError());
    
    // Build adjacency lists
    BuildAdjacencyListsKernel<<<blocks_bonds, threads_per_block>>>(
        dev_graph.adjacency_lists,
        dev_bonds,
        num_bonds,
        dev_edge_counts
    );
    CUDA_CHECK(cudaGetLastError());
    
    // Wait for completion
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back to host
    CopyNodeFeaturesFromDevice(out_features, dev_graph.node_features, 
                               num_atoms, num_features);
    CopyAdjacencyListsFromDevice(out_adj_lists, dev_graph.adjacency_lists,
                                 dev_edge_counts, 3);
    
    // Cleanup
    cudaFree(dev_bonds);
    cudaFree(dev_edge_counts);
    FreeDeviceGraph(dev_graph);
}

} // namespace cuda
} // namespace molecule_generation
