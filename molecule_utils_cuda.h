/**
 * @file molecule_utils_cuda.h
 * @brief CUDA header file for GPU-accelerated molecule utilities using OpenBabel
 * 
 * This file provides CUDA device/host code for parallel molecule handling,
 * atom feature extraction, and graph representation on GPU.
 */

#ifndef MOLECULE_UTILS_CUDA_H
#define MOLECULE_UTILS_CUDA_H

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <vector>
#include <string>
#include <map>
#include <cstdint>

// Error checking macro for CUDA calls
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

namespace molecule_generation {
namespace cuda {

// ============================================================================
// Device-side data structures
// ============================================================================

// Bond type enumeration (mirrors host enum)
enum class DeviceBondType : int {
    SINGLE = 0,
    DOUBLE = 1,
    TRIPLE = 2,
    INVALID = -1
};

// Feature type enumeration (mirrors host enum)
enum class DeviceFeatureType {
    CategoryId = 1,
    BoolValue = 2,
    PositiveNumber = 3,
    Other = 4
};

// Device structure to hold node features (fixed-size for GPU memory layout)
struct DeviceNodeFeatures {
    static constexpr int MAX_REAL_FEATURES = 64;  // Maximum real-valued features per atom
    static constexpr int MAX_CATEGORICAL_CLASSES = 128;  // Maximum categorical classes
    
    float real_valued_features[MAX_REAL_FEATURES];
    int num_real_features;
    int categorical_feature;  // Single categorical feature (index)
    int num_categorical_classes;
    bool has_categorical;
    
    __device__ DeviceNodeFeatures() 
        : num_real_features(0), categorical_feature(0), 
          num_categorical_classes(0), has_categorical(false) {
        for (int i = 0; i < MAX_REAL_FEATURES; ++i) {
            real_valued_features[i] = 0.0f;
        }
    }
};

// Device structure to hold atomic properties for parallel processing
struct DeviceAtomProperties {
    int atomic_num;           // Atomic number
    int formal_charge;        // Formal charge
    int explicit_degree;      // Number of explicit bonds
    int implicit_h_count;     // Number of implicit hydrogens
    int isotope;              // Isotope number
    double atomic_mass;       // Atomic mass
    int total_valence;        // Total valence
    int spin_multiplicity;    // Spin multiplicity (for radicals)
    bool is_aromatic;         // Aromaticity flag
    bool in_ring;             // Ring membership
    int ring_sizes[13];       // Ring sizes (3-15), 0 if not in ring of that size
    
    __device__ DeviceAtomProperties() 
        : atomic_num(0), formal_charge(0), explicit_degree(0),
          implicit_h_count(0), isotope(0), atomic_mass(0.0),
          total_valence(0), spin_multiplicity(1),
          is_aromatic(false), in_ring(false) {
        for (int i = 0; i < 13; ++i) {
            ring_sizes[i] = 0;
        }
    }
};

// Device structure to hold bond information
struct DeviceBondInfo {
    int begin_atom_idx;       // Begin atom index (0-based)
    int end_atom_idx;         // End atom index (0-based)
    int bond_type;            // Bond type (0=single, 1=double, 2=triple)
    bool is_aromatic;         // Aromaticity flag
    
    __device__ DeviceBondInfo() 
        : begin_atom_idx(-1), end_atom_idx(-1), 
          bond_type(-1), is_aromatic(false) {}
};

// Device structure to hold molecular graph data
struct DeviceMolecularGraph {
    int num_atoms;
    int num_bonds;
    
    // Pointers to device memory
    DeviceAtomProperties* atom_properties;  // [num_atoms]
    float* node_features;                   // [num_atoms * num_features]
    int num_features;
    int* adjacency_lists[3];                // [bond_type][2 * num_edges]
    int num_edges[3];                       // Number of edges per bond type
    
    __device__ DeviceMolecularGraph() 
        : num_atoms(0), num_bonds(0), 
          atom_properties(nullptr), node_features(nullptr),
          num_features(0) {
        for (int i = 0; i < 3; ++i) {
            adjacency_lists[i] = nullptr;
            num_edges[i] = 0;
        }
    }
};

// ============================================================================
// Host-side configuration structures
// ============================================================================

// Configuration for feature extractors
struct FeaturizerConfig {
    bool encode_degree_onehot;
    bool encode_charge_onehot;
    bool encode_radical_onehot;
    bool encode_ring_sizes;
    
    int min_degree;
    int max_degree;
    int min_charge;
    int max_charge;
    int min_radical;
    int max_radical;
    
    static constexpr int MIN_RING_SIZE = 3;
    static constexpr int MAX_RING_SIZE = 15;
    
    __host__ __device__ FeaturizerConfig()
        : encode_degree_onehot(false), encode_charge_onehot(false),
          encode_radical_onehot(false), encode_ring_sizes(true),
          min_degree(1), max_degree(1), min_charge(0), max_charge(0),
          min_radical(0), max_radical(0) {}
};

// ============================================================================
// CUDA Kernel declarations
// ============================================================================

/**
 * Kernel to extract atom properties from preprocessed data
 * @param atom_props Output device array of atom properties
 * @param atomic_nums Input array of atomic numbers
 * @param charges Input array of formal charges
 * @param degrees Input array of explicit degrees
 * @param ... other input arrays
 * @param num_atoms Number of atoms
 */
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
);

/**
 * Kernel to compute node features from atom properties
 * @param output_features Output feature matrix [num_atoms * num_features]
 * @param atom_props Input atom properties
 * @param config Featurizer configuration
 * @param num_atoms Number of atoms
 * @param num_features Number of features per atom
 */
__global__ void ComputeNodeFeaturesKernel(
    float* output_features,
    const DeviceAtomProperties* atom_props,
    const FeaturizerConfig config,
    int num_atoms,
    int num_features
);

/**
 * Kernel to build adjacency lists from bond data
 * @param adj_lists Output adjacency lists (3 bond types)
 * @param bonds Input bond information
 * @param num_bonds Number of bonds
 * @param edge_counts Output edge counts per bond type
 */
__global__ void BuildAdjacencyListsKernel(
    int** adj_lists,
    const DeviceBondInfo* bonds,
    int num_bonds,
    int* edge_counts
);

/**
 * Kernel to normalize features (optional post-processing)
 * @param features Feature matrix to normalize
 * @param num_atoms Number of atoms
 * @param num_features Number of features per atom
 */
__global__ void NormalizeFeaturesKernel(
    float* features,
    int num_atoms,
    int num_features
);

// ============================================================================
// Host-side utility functions
// ============================================================================

/**
 * Allocate device memory for a molecular graph
 * @param graph Device graph structure to populate
 * @param num_atoms Number of atoms
 * @param num_bonds Number of bonds
 * @param num_features Number of features per atom
 * @return cudaSuccess on success
 */
cudaError_t AllocateDeviceGraph(
    DeviceMolecularGraph& graph,
    int num_atoms,
    int num_bonds,
    int num_features
);

/**
 * Free device memory for a molecular graph
 * @param graph Device graph structure to free
 */
void FreeDeviceGraph(DeviceMolecularGraph& graph);

/**
 * Copy atom properties from host to device
 * @param device_props Destination device array
 * @param host_props Source host vector
 * @param num_atoms Number of atoms
 */
void CopyAtomPropertiesToDevice(
    DeviceAtomProperties* device_props,
    const std::vector<DeviceAtomProperties>& host_props
);

/**
 * Copy node features from device to host
 * @param host_features Destination host vector
 * @param device_features Source device array
 * @param num_atoms Number of atoms
 * @param num_features Number of features per atom
 */
void CopyNodeFeaturesFromDevice(
    std::vector<float>& host_features,
    const float* device_features,
    int num_atoms,
    int num_features
);

/**
 * Copy adjacency lists from device to host
 * @param host_adj_lists Destination host vectors
 * @param device_adj_lists Source device arrays
 * @param num_edge_types Number of edge types (3)
 */
void CopyAdjacencyListsFromDevice(
    std::vector<std::vector<std::pair<int, int>>>& host_adj_lists,
    int** device_adj_lists,
    const int* device_edge_counts,
    int num_edge_types
);

/**
 * Launch the full GPU pipeline for molecule featurization
 * @param atom_props Host atom properties
 * @param bonds Host bond information
 * @param config Featurizer configuration
 * @param out_features Output host features
 * @param out_adj_lists Output host adjacency lists
 */
void RunGPUPipeline(
    const std::vector<DeviceAtomProperties>& atom_props,
    const std::vector<DeviceBondInfo>& bonds,
    const FeaturizerConfig& config,
    std::vector<float>& out_features,
    std::vector<std::vector<std::pair<int, int>>>& out_adj_lists
);

} // namespace cuda
} // namespace molecule_generation

#endif // MOLECULE_UTILS_CUDA_H
