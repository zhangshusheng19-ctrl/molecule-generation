/**
 * @file molecule_utils_wrapper.h
 * @brief Wrapper that integrates OpenBabel (CPU) with CUDA (GPU) processing
 * 
 * This file provides a unified interface that:
 * 1. Uses OpenBabel to parse molecules and extract raw data (CPU)
 * 2. Transfers data to GPU for parallel feature computation (CUDA)
 * 3. Returns results to host
 */

#ifndef MOLECULE_UTILS_WRAPPER_H
#define MOLECULE_UTILS_WRAPPER_H

#include "molecule_utils.h"      // OpenBabel-based CPU utilities
#include "molecule_utils_cuda.h" // CUDA GPU utilities

#include <openbabel/mol.h>
#include <openbabel/atom.h>
#include <openbabel/bond.h>

#include <vector>
#include <string>
#include <memory>

namespace molecule_generation {

// Result structure combining features and graph information
struct MoleculeProcessingResult {
    std::vector<float> node_features;
    int num_categorical_classes;
    std::vector<std::string> node_types;
    std::vector<std::vector<std::pair<int, int>>> adjacency_lists;
    std::string smiles;
    int num_atoms;
    int num_bonds;
    
    MoleculeProcessingResult() 
        : num_categorical_classes(0), num_atoms(0), num_bonds(0) {}
};

// Configuration for GPU-accelerated processing
struct GPUProcessingConfig {
    bool use_gpu;
    cuda::FeaturizerConfig featurizer_config;
    
    GPUProcessingConfig() : use_gpu(true) {}
};

/**
 * Main wrapper class for molecule processing
 * 
 * This class provides a unified interface for:
 * - Parsing SMILES strings using OpenBabel (CPU)
 * - Extracting atom properties using OpenBabel (CPU)
 * - Computing features on GPU using CUDA kernels
 * - Building adjacency lists on GPU
 */
class MoleculeProcessor {
private:
    GPUProcessingConfig config_;
    std::unique_ptr<AtomTypeFeatureExtractor> atom_type_extractor_;
    bool metadata_frozen_;
    
    /**
     * Extract raw atom properties from OpenBabel OBMol
     * @param mol OpenBabel molecule
     * @return Vector of device-compatible atom properties
     */
    std::vector<cuda::DeviceAtomProperties> ExtractAtomProperties(
        OpenBabel::OBMol* mol
    );
    
    /**
     * Extract bond information from OpenBabel OBMol
     * @param mol OpenBabel molecule
     * @return Vector of device-compatible bond info
     */
    std::vector<cuda::DeviceBondInfo> ExtractBondInfo(
        OpenBabel::OBMol* mol
    );
    
public:
    MoleculeProcessor();
    ~MoleculeProcessor();
    
    /**
     * Set processing configuration
     * @param config GPU processing configuration
     */
    void SetConfig(const GPUProcessingConfig& config);
    
    /**
     * Get current configuration
     * @return Current GPU processing configuration
     */
    const GPUProcessingConfig& GetConfig() const { return config_; }
    
    /**
     * Prepare metadata by scanning molecules
     * Call this before processing to build vocabulary
     * @param molecules Vector of molecules to scan
     */
    void PrepareMetadata(const std::vector<OpenBabel::OBMol*>& molecules);
    
    /**
     * Freeze metadata (prevent further modifications)
     */
    void FreezeMetadata();
    
    /**
     * Process a single molecule
     * @param smiles SMILES string
     * @return Processing result with features and graph
     */
    MoleculeProcessingResult ProcessMolecule(const std::string& smiles);
    
    /**
     * Process multiple molecules in batch
     * @param smiles_list List of SMILES strings
     * @return Vector of processing results
     */
    std::vector<MoleculeProcessingResult> ProcessMolecules(
        const std::vector<std::string>& smiles_list
    );
    
    /**
     * Process a pre-loaded OpenBabel molecule
     * @param mol OpenBabel molecule pointer
     * @return Processing result with features and graph
     */
    MoleculeProcessingResult ProcessMolecule(OpenBabel::OBMol* mol);
    
    /**
     * Get the number of features that will be generated
     * @return Number of features per atom
     */
    int GetNumFeatures() const;
};

/**
 * Utility function to check CUDA availability
 * @return true if CUDA device is available
 */
bool IsCUDAAvailable();

/**
 * Utility function to get CUDA device info
 * @return String with device name and properties
 */
std::string GetCUDADeviceInfo();

} // namespace molecule_generation

#endif // MOLECULE_UTILS_WRAPPER_H
