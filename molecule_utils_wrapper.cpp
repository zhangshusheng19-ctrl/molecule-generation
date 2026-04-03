/**
 * @file molecule_utils_wrapper.cpp
 * @brief Implementation of the OpenBabel-CUDA wrapper for molecule processing
 */

#include "molecule_utils_wrapper.h"
#include "molecule_utils_cuda.h"

#include <openbabel/elements.h>
#include <stdexcept>
#include <sstream>
#include <iostream>

namespace molecule_generation {

// ============================================================================
// MoleculeProcessor Implementation
// ============================================================================

MoleculeProcessor::MoleculeProcessor() 
    : metadata_frozen_(false) {
    atom_type_extractor_ = std::make_unique<AtomTypeFeatureExtractor>();
}

MoleculeProcessor::~MoleculeProcessor() {
    // Cleanup handled by unique_ptr
}

void MoleculeProcessor::SetConfig(const GPUProcessingConfig& config) {
    if (metadata_frozen_) {
        throw std::runtime_error("Cannot change config after metadata is frozen");
    }
    config_ = config;
}

void MoleculeProcessor::PrepareMetadata(
    const std::vector<OpenBabel::OBMol*>& molecules
) {
    if (metadata_frozen_) {
        throw std::runtime_error("Cannot prepare metadata after it has been frozen");
    }
    
    for (auto* mol : molecules) {
        if (!mol) continue;
        
        for (OpenBabel::OBAtomIterator atom = mol->BeginAtoms(); 
             atom != mol->EndAtoms(); ++atom) {
            atom_type_extractor_->PrepareMetadata(*atom);
        }
    }
}

void MoleculeProcessor::FreezeMetadata() {
    if (!atom_type_extractor_->IsMetadataInitialised()) {
        atom_type_extractor_->MarkMetadataInitialised();
    }
    metadata_frozen_ = true;
}

std::vector<cuda::DeviceAtomProperties> MoleculeProcessor::ExtractAtomProperties(
    OpenBabel::OBMol* mol
) {
    std::vector<cuda::DeviceAtomProperties> props;
    
    if (!mol) return props;
    
    for (OpenBabel::OBAtomIterator atom = mol->BeginAtoms(); 
         atom != mol->EndAtoms(); ++atom) {
        cuda::DeviceAtomProperties ap;
        
        ap.atomic_num = (*atom)->GetAtomicNum();
        ap.formal_charge = (*atom)->GetFormalCharge();
        ap.explicit_degree = (*atom)->GetExplicitDegree();
        ap.implicit_h_count = (*atom)->GetImplicitHCount();
        ap.isotope = (*atom)->GetIsotope();
        ap.atomic_mass = (*atom)->GetAtomicMass();
        ap.total_valence = (*atom)->GetTotalValence();
        ap.spin_multiplicity = (*atom)->GetSpinMultiplicity();
        ap.is_aromatic = (*atom)->IsAromatic();
        ap.in_ring = (*atom)->IsInRing();
        
        // Extract ring sizes (3-15)
        for (int ring_size = 3; ring_size <= 15; ++ring_size) {
            if ((*atom)->IsInRingSize(ring_size)) {
                ap.ring_sizes[ring_size - 3] = 1;
            } else {
                ap.ring_sizes[ring_size - 3] = 0;
            }
        }
        
        props.push_back(ap);
    }
    
    return props;
}

std::vector<cuda::DeviceBondInfo> MoleculeProcessor::ExtractBondInfo(
    OpenBabel::OBMol* mol
) {
    std::vector<cuda::DeviceBondInfo> bonds;
    
    if (!mol) return bonds;
    
    // Kekulize if needed
    if (NeedKekulize(mol)) {
        KekulizeIfNeeded(mol);
    }
    
    for (OpenBabel::OBBondIterator bond = mol->BeginBonds(); 
         bond != mol->EndBonds(); ++bond) {
        cuda::DeviceBondInfo bi;
        
        unsigned int order = (*bond)->GetBondOrder();
        
        // Map bond order to type
        switch (order) {
            case 1:
            case 5:  // Aromatic -> treat as single
                bi.bond_type = 0;  // SINGLE
                break;
            case 2:
                bi.bond_type = 1;  // DOUBLE
                break;
            case 3:
                bi.bond_type = 2;  // TRIPLE
                break;
            default:
                continue;  // Skip unknown bond types
        }
        
        bi.begin_atom_idx = (*bond)->GetBeginAtomIdx() - 1;  // Convert to 0-based
        bi.end_atom_idx = (*bond)->GetEndAtomIdx() - 1;
        bi.is_aromatic = (order == 5);
        
        bonds.push_back(bi);
    }
    
    return bonds;
}

MoleculeProcessingResult MoleculeProcessor::ProcessMolecule(const std::string& smiles) {
    OpenBabel::OBMol* mol = SmilesToMol(smiles);
    if (!mol) {
        throw std::runtime_error("Failed to parse SMILES: " + smiles);
    }
    
    MoleculeProcessingResult result = ProcessMolecule(mol);
    result.smiles = smiles;
    
    delete mol;
    return result;
}

MoleculeProcessingResult MoleculeProcessor::ProcessMolecule(OpenBabel::OBMol* mol) {
    MoleculeProcessingResult result;
    
    if (!mol) {
        return result;
    }
    
    result.num_atoms = mol->NumAtoms();
    result.num_bonds = mol->NumBonds();
    
    // Extract node types using OpenBabel
    for (OpenBabel::OBAtomIterator atom = mol->BeginAtoms(); 
         atom != mol->EndAtoms(); ++atom) {
        result.node_types.push_back(GetAtomSymbol(*atom));
    }
    
    // Extract raw properties from OpenBabel
    auto atom_props = ExtractAtomProperties(mol);
    auto bond_info = ExtractBondInfo(mol);
    
    if (config_.use_gpu && IsCUDAAvailable()) {
        // Use GPU pipeline
        cuda::RunGPUPipeline(
            atom_props,
            bond_info,
            config_.featurizer_config,
            result.node_features,
            result.adjacency_lists
        );
    } else {
        // Fallback to CPU processing
        // For now, we'll use a simple CPU implementation
        // In production, you might want a full CPU fallback
        
        int num_features = GetNumFeatures();
        result.node_features.resize(result.num_atoms * num_features, 0.0f);
        
        // Simple CPU feature computation (mirrors GPU kernel logic)
        for (size_t i = 0; i < atom_props.size(); ++i) {
            const auto& ap = atom_props[i];
            float* features = result.node_features.data() + i * num_features;
            
            int feat_idx = 0;
            features[feat_idx++] = static_cast<float>(ap.atomic_num) / 100.0f;
            features[feat_idx++] = static_cast<float>(ap.formal_charge) / 10.0f;
            features[feat_idx++] = static_cast<float>(ap.explicit_degree);
            features[feat_idx++] = static_cast<float>(ap.formal_charge);
            features[feat_idx++] = static_cast<float>(
                (ap.spin_multiplicity > 1) ? (ap.spin_multiplicity - 1) : 0
            );
            features[feat_idx++] = static_cast<float>(ap.isotope);
            features[feat_idx++] = static_cast<float>(ap.atomic_mass) / 200.0f;
            features[feat_idx++] = static_cast<float>(ap.total_valence);
            features[feat_idx++] = static_cast<float>(ap.implicit_h_count);
            features[feat_idx++] = ap.is_aromatic ? 1.0f : 0.0f;
            features[feat_idx++] = ap.in_ring ? 1.0f : 0.0f;
            
            if (config_.featurizer_config.encode_ring_sizes) {
                for (int ring_size = 3; ring_size < 15; ++ring_size) {
                    features[feat_idx++] = (ap.ring_sizes[ring_size - 3] > 0) ? 1.0f : 0.0f;
                }
            }
        }
        
        // Build adjacency lists on CPU
        result.adjacency_lists.resize(3);
        for (const auto& bond : bond_info) {
            if (bond.bond_type >= 0 && bond.bond_type < 3) {
                result.adjacency_lists[bond.bond_type].push_back(
                    std::make_pair(bond.begin_atom_idx, bond.end_atom_idx)
                );
            }
        }
    }
    
    result.num_categorical_classes = 0;  // Not using categorical features in this version
    
    return result;
}

std::vector<MoleculeProcessingResult> MoleculeProcessor::ProcessMolecules(
    const std::vector<std::string>& smiles_list
) {
    std::vector<MoleculeProcessingResult> results;
    results.reserve(smiles_list.size());
    
    for (const auto& smiles : smiles_list) {
        results.push_back(ProcessMolecule(smiles));
    }
    
    return results;
}

int MoleculeProcessor::GetNumFeatures() const {
    const auto& config = config_.featurizer_config;
    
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
        num_features += cuda::FeaturizerConfig::MAX_RING_SIZE - 
                        cuda::FeaturizerConfig::MIN_RING_SIZE;
    }
    
    return num_features;
}

// ============================================================================
// CUDA Utility Functions
// ============================================================================

bool IsCUDAAvailable() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    
    if (err != cudaSuccess || device_count == 0) {
        return false;
    }
    
    return true;
}

std::string GetCUDADeviceInfo() {
    std::ostringstream oss;
    
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    
    if (err != cudaSuccess) {
        oss << "CUDA error: " << cudaGetErrorString(err);
        return oss.str();
    }
    
    if (device_count == 0) {
        oss << "No CUDA devices found";
        return oss.str();
    }
    
    oss << "Found " << device_count << " CUDA device(s)\n";
    
    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        
        oss << "\nDevice " << i << ": " << prop.name << "\n";
        oss << "  Compute Capability: " << prop.major << "." << prop.minor << "\n";
        oss << "  Global Memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB\n";
        oss << "  Multiprocessors: " << prop.multiProcessorCount << "\n";
        oss << "  Max Threads per Block: " << prop.maxThreadsPerBlock << "\n";
    }
    
    return oss.str();
}

} // namespace molecule_generation
