/**
 * @file test_molecule_cuda.cpp
 * @brief Test program for CUDA-accelerated molecule utilities
 * 
 * This program tests the integration of OpenBabel (CPU) with CUDA (GPU)
 * for molecule processing and feature extraction.
 */

#include "molecule_utils_wrapper.h"
#include <iostream>
#include <iomanip>

using namespace molecule_generation;

void printFeatures(const std::vector<float>& features, int num_atoms, int max_display = 5) {
    std::cout << "Node Features (" << num_atoms << " atoms):\n";
    
    int display_atoms = std::min(num_atoms, max_display);
    int num_features = features.size() / num_atoms;
    
    for (int i = 0; i < display_atoms; ++i) {
        std::cout << "  Atom " << i << ": [";
        for (int j = 0; j < num_features && j < 12; ++j) {  // Show first 12 features
            std::cout << std::fixed << std::setprecision(3) << features[i * num_features + j];
            if (j < num_features - 1 && j < 11) std::cout << ", ";
        }
        if (num_features > 12) std::cout << ", ...";
        std::cout << "]\n";
    }
    
    if (num_atoms > max_display) {
        std::cout << "  ... (" << (num_atoms - max_display) << " more atoms)\n";
    }
}

void printAdjacencyLists(
    const std::vector<std::vector<std::pair<int, int>>>& adj_lists
) {
    const char* bond_names[] = {"SINGLE", "DOUBLE", "TRIPLE"};
    
    for (size_t i = 0; i < adj_lists.size(); ++i) {
        std::cout << "  " << bond_names[i] << " bonds: ";
        if (adj_lists[i].empty()) {
            std::cout << "(none)";
        } else {
            std::cout << adj_lists[i].size() << " edges\n";
            for (size_t j = 0; j < adj_lists[i].size() && j < 5; ++j) {
                std::cout << "    (" << adj_lists[i][j].first 
                          << " <-> " << adj_lists[i][j].second << ")";
                if (j < adj_lists[i].size() - 1) std::cout << ", ";
            }
            if (adj_lists[i].size() > 5) {
                std::cout << "\n    ... (" << (adj_lists[i].size() - 5) << " more)";
            }
        }
        std::cout << "\n";
    }
}

int main(int argc, char** argv) {
    std::cout << "=== CUDA-Accelerated Molecule Processing Test ===\n\n";
    
    // Check CUDA availability
    std::cout << "CUDA Status: " << (IsCUDAAvailable() ? "Available" : "Not Available") << "\n";
    if (IsCUDAAvailable()) {
        std::cout << GetCUDADeviceInfo() << "\n";
    }
    std::cout << "\n";
    
    // Create processor
    MoleculeProcessor processor;
    
    // Configure GPU processing
    GPUProcessingConfig config;
    config.use_gpu = IsCUDAAvailable();  // Use GPU if available
    config.featurizer_config.encode_ring_sizes = true;
    config.featurizer_config.encode_degree_onehot = false;
    config.featurizer_config.encode_charge_onehot = false;
    config.featurizer_config.encode_radical_onehot = false;
    
    processor.SetConfig(config);
    
    std::cout << "Processing configuration:\n";
    std::cout << "  Use GPU: " << (config.use_gpu ? "Yes" : "No") << "\n";
    std::cout << "  Encode ring sizes: " 
              << (config.featurizer_config.encode_ring_sizes ? "Yes" : "No") << "\n";
    std::cout << "  Number of features: " << processor.GetNumFeatures() << "\n\n";
    
    // Test molecules
    std::vector<std::string> test_smiles = {
        "c1ccccc1",      // Benzene
        "CCO",           // Ethanol
        "CC(=O)O",       // Acetic acid
        "C1CCCCC1",      // Cyclohexane
        "C=CC=C",        // Butadiene
        "C#C",           // Acetylene
        "c1cc2ccccc2cc1" // Naphthalene
    };
    
    std::cout << "Testing with " << test_smiles.size() << " molecules:\n\n";
    
    for (const auto& smiles : test_smiles) {
        try {
            std::cout << "----------------------------------------\n";
            std::cout << "SMILES: " << smiles << "\n";
            
            auto result = processor.ProcessMolecule(smiles);
            
            std::cout << "  Atoms: " << result.num_atoms << "\n";
            std::cout << "  Bonds: " << result.num_bonds << "\n";
            std::cout << "  Node types: ";
            for (size_t i = 0; i < result.node_types.size() && i < 10; ++i) {
                std::cout << result.node_types[i];
                if (i < result.node_types.size() - 1 && i < 9) std::cout << ", ";
            }
            if (result.node_types.size() > 10) std::cout << "...";
            std::cout << "\n";
            
            printFeatures(result.node_features, result.num_atoms);
            std::cout << "\n";
            
            printAdjacencyLists(result.adjacency_lists);
            std::cout << "\n";
            
        } catch (const std::exception& e) {
            std::cerr << "Error processing " << smiles << ": " << e.what() << "\n";
        }
    }
    
    // Test batch processing
    std::cout << "========================================\n";
    std::cout << "Batch Processing Test\n";
    std::cout << "========================================\n\n";
    
    auto results = processor.ProcessMolecules(test_smiles);
    std::cout << "Processed " << results.size() << " molecules in batch\n";
    
    size_t total_atoms = 0;
    for (const auto& r : results) {
        total_atoms += r.num_atoms;
    }
    std::cout << "Total atoms processed: " << total_atoms << "\n";
    
    std::cout << "\n=== Test Complete ===\n";
    
    return 0;
}
