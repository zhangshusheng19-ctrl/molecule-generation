/**
 * @file molecule_utils.cpp
 * @brief Implementation of molecule utilities using OpenBabel
 * 
 * This file implements C++ wrappers around OpenBabel for molecule handling,
 * atom feature extraction, and graph representation similar to the Python
 * rdkit_helpers.py and molecule_dataset_utils.py files.
 */

#include "molecule_utils.h"

#include <openbabel/elements.h>
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <cmath>

namespace molecule_generation {

// ============================================================================
// AtomFeatureExtractor base class implementation
// ============================================================================

std::vector<float> AtomFeatureExtractor::GetMaskedFeatures() const {
    std::vector<float> features(GetFeatureWidth(), 0.0f);
    
    // For categorical feature encodings, we use the first entry as "unknown" by convention
    if (GetFeatureType() == FeatureType::CategoryId) {
        features[0] = 1.0f;
    }
    // For boolean features, we set the value to 0.5
    else if (GetFeatureType() == FeatureType::BoolValue) {
        features[0] = 0.5f;
    }
    
    return features;
}

// ============================================================================
// AtomTypeFeatureExtractor implementation
// ============================================================================

AtomTypeFeatureExtractor::AtomTypeFeatureExtractor() 
    : metadata_initialised(false) {
    // Initialize vocabulary with UNK token
    atom_type_vocabulary["UNK"] = 0;
}

int AtomTypeFeatureExtractor::GetFeatureWidth() const {
    return static_cast<int>(atom_type_vocabulary.size());
}

void AtomTypeFeatureExtractor::PrepareMetadata(OpenBabel::OBAtom* atom) {
    if (metadata_initialised) {
        throw std::runtime_error("Cannot modify metadata of FeatureExtractor with frozen metadata.");
    }
    
    std::string atom_symbol = GetAtomSymbol(atom);
    if (atom_type_vocabulary.find(atom_symbol) == atom_type_vocabulary.end()) {
        atom_type_vocabulary[atom_symbol] = static_cast<int>(atom_type_vocabulary.size());
    }
}

void AtomTypeFeatureExtractor::MarkMetadataInitialised() {
    for (const auto& kv : atom_type_vocabulary) {
        index_to_atom_type[kv.second] = kv.first;
    }
    metadata_initialised = true;
}

std::vector<float> AtomTypeFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    return FeaturiseTypeName(GetAtomSymbol(atom));
}

int AtomTypeFeatureExtractor::TypeNameToIndex(const std::string& type_name) const {
    auto it = atom_type_vocabulary.find(type_name);
    if (it != atom_type_vocabulary.end()) {
        return it->second;
    }
    return 0; // Return index of UNK
}

std::vector<float> AtomTypeFeatureExtractor::FeaturiseTypeName(const std::string& type_name) const {
    if (!metadata_initialised) {
        throw std::runtime_error("Trying to use FeatureExtractor without frozen metadata.");
    }
    
    std::vector<float> features(GetFeatureWidth(), 0.0f);
    int idx = TypeNameToIndex(type_name);
    features[idx] = 1.0f;
    return features;
}

// ============================================================================
// AtomDegreeFeatureExtractor implementation
// ============================================================================

AtomDegreeFeatureExtractor::AtomDegreeFeatureExtractor(bool encode_as_onehot)
    : encode_as_onehot(encode_as_onehot),
      min_known_degree(1),
      max_known_degree(1),
      metadata_initialised(false) {}

FeatureType AtomDegreeFeatureExtractor::GetFeatureType() const {
    if (encode_as_onehot) {
        return FeatureType::CategoryId;
    }
    return FeatureType::PositiveNumber;
}

int AtomDegreeFeatureExtractor::GetFeatureWidth() const {
    if (encode_as_onehot) {
        // Note that we use the first entry of the one-hot vector to signify "unknown"
        return 1 + max_known_degree - min_known_degree + 1;
    }
    return 1;
}

void AtomDegreeFeatureExtractor::PrepareMetadata(OpenBabel::OBAtom* atom) {
    if (metadata_initialised) {
        throw std::runtime_error("Cannot modify metadata of FeatureExtractor with frozen metadata.");
    }
    
    // Use GetExplicitDegree() which returns the number of explicit bonds (equivalent to RDKit's GetDegree)
    int degree = atom->GetExplicitDegree();
    min_known_degree = std::min(min_known_degree, degree);
    max_known_degree = std::max(max_known_degree, degree);
}

std::vector<float> AtomDegreeFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    if (!metadata_initialised) {
        throw std::runtime_error("Trying to use FeatureExtractor without frozen metadata.");
    }
    
    int degree = atom->GetExplicitDegree();
    
    if (encode_as_onehot) {
        std::vector<float> features(GetFeatureWidth(), 0.0f);
        features[1 + degree - min_known_degree] = 1.0f;
        return features;
    }
    return {static_cast<float>(degree)};
}

// ============================================================================
// AtomChargeFeatureExtractor implementation
// ============================================================================

AtomChargeFeatureExtractor::AtomChargeFeatureExtractor(bool encode_as_onehot)
    : encode_as_onehot(encode_as_onehot),
      min_known_charge(0),
      max_known_charge(0),
      metadata_initialised(false) {}

FeatureType AtomChargeFeatureExtractor::GetFeatureType() const {
    if (encode_as_onehot) {
        return FeatureType::CategoryId;
    }
    return FeatureType::PositiveNumber;
}

int AtomChargeFeatureExtractor::GetFeatureWidth() const {
    if (encode_as_onehot) {
        // Note that we use the first entry of the one-hot vector to signify "unknown"
        return 1 + max_known_charge - min_known_charge + 1;
    }
    return 1;
}

void AtomChargeFeatureExtractor::PrepareMetadata(OpenBabel::OBAtom* atom) {
    if (metadata_initialised) {
        throw std::runtime_error("Cannot modify metadata of FeatureExtractor with frozen metadata.");
    }
    
    int charge = atom->GetFormalCharge();
    min_known_charge = std::min(min_known_charge, charge);
    max_known_charge = std::max(max_known_charge, charge);
}

std::vector<float> AtomChargeFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    if (!metadata_initialised) {
        throw std::runtime_error("Trying to use FeatureExtractor without frozen metadata.");
    }
    
    int charge = atom->GetFormalCharge();
    
    if (encode_as_onehot) {
        std::vector<float> features(GetFeatureWidth(), 0.0f);
        features[1 + charge - min_known_charge] = 1.0f;
        return features;
    }
    return {static_cast<float>(charge)};
}

// ============================================================================
// AtomNumRadicalElectronsFeatureExtractor implementation
// ============================================================================

AtomNumRadicalElectronsFeatureExtractor::AtomNumRadicalElectronsFeatureExtractor(bool encode_as_onehot)
    : encode_as_onehot(encode_as_onehot),
      min_known_num(0),
      max_known_num(0),
      metadata_initialised(false) {}

FeatureType AtomNumRadicalElectronsFeatureExtractor::GetFeatureType() const {
    if (encode_as_onehot) {
        return FeatureType::CategoryId;
    }
    return FeatureType::PositiveNumber;
}

int AtomNumRadicalElectronsFeatureExtractor::GetFeatureWidth() const {
    if (encode_as_onehot) {
        // Note that we use the first entry of the one-hot vector to signify "unknown"
        return 1 + max_known_num - min_known_num + 1;
    }
    return 1;
}

void AtomNumRadicalElectronsFeatureExtractor::PrepareMetadata(OpenBabel::OBAtom* atom) {
    if (metadata_initialised) {
        throw std::runtime_error("Cannot modify metadata of FeatureExtractor with frozen metadata.");
    }
    
    // Use GetSpinMultiplicity() - radical electrons can be inferred from this
    // Spin multiplicity of 2 means 1 unpaired electron (radical)
    int spin_mult = atom->GetSpinMultiplicity();
    int num_radical = (spin_mult > 1) ? (spin_mult - 1) : 0;
    min_known_num = std::min(min_known_num, num_radical);
    max_known_num = std::max(max_known_num, num_radical);
}

std::vector<float> AtomNumRadicalElectronsFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    if (!metadata_initialised) {
        throw std::runtime_error("Trying to use FeatureExtractor without frozen metadata.");
    }
    
    // Use GetSpinMultiplicity() - radical electrons can be inferred from this
    int spin_mult = atom->GetSpinMultiplicity();
    int num_radical = (spin_mult > 1) ? (spin_mult - 1) : 0;
    
    if (encode_as_onehot) {
        std::vector<float> features(GetFeatureWidth(), 0.0f);
        features[1 + num_radical - min_known_num] = 1.0f;
        return features;
    }
    return {static_cast<float>(num_radical)};
}

// ============================================================================
// AtomIsotopeFeatureExtractor implementation
// ============================================================================

AtomIsotopeFeatureExtractor::AtomIsotopeFeatureExtractor()
    : metadata_initialised(true) {}

std::vector<float> AtomIsotopeFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    return {static_cast<float>(atom->GetIsotope())};
}

// ============================================================================
// AtomMassFeatureExtractor implementation
// ============================================================================

AtomMassFeatureExtractor::AtomMassFeatureExtractor()
    : metadata_initialised(true) {}

std::vector<float> AtomMassFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    return {static_cast<float>(atom->GetAtomicMass())};
}

// ============================================================================
// AtomValenceFeatureExtractor implementation
// ============================================================================

AtomValenceFeatureExtractor::AtomValenceFeatureExtractor()
    : metadata_initialised(true) {}

std::vector<float> AtomValenceFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    return {static_cast<float>(atom->GetTotalValence())};
}

// ============================================================================
// AtomNumHydrogensFeatureExtractor implementation
// ============================================================================

AtomNumHydrogensFeatureExtractor::AtomNumHydrogensFeatureExtractor()
    : metadata_initialised(true) {}

std::vector<float> AtomNumHydrogensFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    // Use ImplicitHCount() for implicit hydrogens
    return {static_cast<float>(atom->GetImplicitHCount())};
}

// ============================================================================
// AtomIsAromaticFeatureExtractor implementation
// ============================================================================

AtomIsAromaticFeatureExtractor::AtomIsAromaticFeatureExtractor()
    : metadata_initialised(true) {}

std::vector<float> AtomIsAromaticFeatureExtractor::Featurise(OpenBabel::OBAtom* atom) {
    std::vector<float> features(1, 0.0f);
    features[0] = atom->IsAromatic() ? 1.0f : 0.0f;
    return features;
}

// ============================================================================
// AtomRingInformationExtractor implementation
// ============================================================================

AtomRingInformationExtractor::AtomRingInformationExtractor(bool encode_ring_sizes)
    : encode_ring_sizes(encode_ring_sizes),
      metadata_initialised(true) {}

FeatureType AtomRingInformationExtractor::GetFeatureType() const {
    if (encode_ring_sizes) {
        return FeatureType::Other;
    }
    return FeatureType::BoolValue;
}

int AtomRingInformationExtractor::GetFeatureWidth() const {
    if (encode_ring_sizes) {
        // Note that we use the first entry to signify "in ring of any size"
        return 1 + MAX_RING_SIZE_TO_CONSIDER - MIN_RING_SIZE_TO_CONSIDER;
    }
    return 1;
}

std::vector<float> AtomRingInformationExtractor::Featurise(OpenBabel::OBAtom* atom) {
    std::vector<float> features(GetFeatureWidth(), 0.0f);
    features[0] = atom->IsInRing() ? 1.0f : 0.0f;
    
    if (encode_ring_sizes) {
        for (int ring_size = MIN_RING_SIZE_TO_CONSIDER; ring_size < MAX_RING_SIZE_TO_CONSIDER; ++ring_size) {
            if (atom->IsInRingSize(ring_size)) {
                features[1 + ring_size - MIN_RING_SIZE_TO_CONSIDER] = 1.0f;
            }
        }
    }
    
    return features;
}

// ============================================================================
// Helper functions (matching rdkit_helpers.py)
// ============================================================================

std::string GetAtomSymbol(OpenBabel::OBAtom* atom) {
    // Use OBElements namespace instead of etab
    std::string atom_symbol = OpenBabel::OBElements::GetSymbol(atom->GetAtomicNum());
    int charge = atom->GetFormalCharge();
    
    int abs_charge = std::abs(charge);
    
    if (charge < 0) {
        atom_symbol += std::string(abs_charge, '-');
    } else if (charge > 0) {
        atom_symbol += std::string(abs_charge, '+');
    }
    
    return atom_symbol;
}

std::string GetTrueSymbol(const std::string& symbol) {
    if (symbol.empty()) return symbol;
    
    char trailing_char = symbol.back();
    if (trailing_char == '-') {
        return symbol.substr(0, symbol.rfind('-'));
    } else if (trailing_char == '+') {
        return symbol.substr(0, symbol.rfind('+'));
    }
    return symbol;
}

int GetChargeFromSymbol(const std::string& symbol) {
    int plus_count = 0;
    int minus_count = 0;
    
    for (char c : symbol) {
        if (c == '+') plus_count++;
        else if (c == '-') minus_count++;
    }
    
    return plus_count - minus_count;
}

OpenBabel::OBMol* SmilesToMol(const std::string& smiles) {
    OpenBabel::OBMol* mol = new OpenBabel::OBMol();
    OpenBabel::OBConversion conv;
    conv.SetInFormat("smi");
    
    if (!conv.ReadString(mol, smiles)) {
        delete mol;
        return nullptr;
    }
    
    return mol;
}

std::string MolToSmiles(OpenBabel::OBMol* mol) {
    if (!mol) return "";
    
    OpenBabel::OBConversion conv;
    conv.SetOutFormat("smi");
    
    // Add options for canonical SMILES
    conv.AddOption("c", OpenBabel::OBConversion::OUTOPTIONS);
    
    return conv.WriteString(mol, true);
}

bool NeedKekulize(OpenBabel::OBMol* mol) {
    for (OpenBabel::OBBondIterator bond = mol->BeginBonds(); bond != mol->EndBonds(); ++bond) {
        unsigned int order = (*bond)->GetBondOrder();
        // Bond order 5 is aromatic in OpenBabel
        if (order == 5) {
            return true;
        }
    }
    return false;
}

void KekulizeIfNeeded(OpenBabel::OBMol* mol) {
    if (NeedKekulize(mol)) {
        // OpenBabel handles kekulization automatically when converting formats
        // We can trigger it by calling SetAromaticPerceived and then converting
        mol->SetAromaticPerceived(false);
    }
}

std::vector<std::vector<std::pair<int, int>>> MoleculeToAdjacencyLists(OpenBabel::OBMol* mol) {
    // Kekulize if needed
    KekulizeIfNeeded(mol);
    
    // Create adjacency lists for each bond type (SINGLE, DOUBLE, TRIPLE)
    std::vector<std::vector<std::pair<int, int>>> adjacency_lists(3);
    
    for (OpenBabel::OBBondIterator bond = mol->BeginBonds(); bond != mol->EndBonds(); ++bond) {
        int bond_type_idx = -1;
        
        unsigned int order = (*bond)->GetBondOrder();
        
        switch (order) {
            case 1:
                bond_type_idx = static_cast<int>(BondType::SINGLE);
                break;
            case 2:
                bond_type_idx = static_cast<int>(BondType::DOUBLE);
                break;
            case 3:
                bond_type_idx = static_cast<int>(BondType::TRIPLE);
                break;
            case 5:
                // Aromatic bond - treat as single after kekulization should have happened
                // or skip if not kekulized
                bond_type_idx = static_cast<int>(BondType::SINGLE);
                break;
            default:
                // Skip other bond types
                continue;
        }
        
        if (bond_type_idx >= 0 && bond_type_idx < 3) {
            int begin_idx = (*bond)->GetBeginAtomIdx() - 1; // OpenBabel uses 1-based indexing
            int end_idx = (*bond)->GetEndAtomIdx() - 1;
            adjacency_lists[bond_type_idx].push_back({begin_idx, end_idx});
        }
    }
    
    return adjacency_lists;
}

NodeFeatures FeaturiseAtoms(
    OpenBabel::OBMol* mol,
    std::vector<AtomFeatureExtractor*>& atom_feature_extractors
) {
    NodeFeatures features;
    
    for (OpenBabel::OBAtomIterator atom = mol->BeginAtoms(); atom != mol->EndAtoms(); ++atom) {
        std::vector<float> atom_features;
        
        for (auto* featuriser : atom_feature_extractors) {
            std::vector<float> feat = featuriser->Featurise(*atom);
            atom_features.insert(atom_features.end(), feat.begin(), feat.end());
        }
        
        features.real_valued_features.push_back(atom_features);
    }
    
    features.has_categorical = false;
    features.num_categorical_classes = 0;
    
    return features;
}

MolecularGraph MoleculeToGraph(
    OpenBabel::OBMol* mol,
    std::vector<AtomFeatureExtractor*>& atom_feature_extractors
) {
    MolecularGraph graph;
    
    // Extract node features
    NodeFeatures node_features = FeaturiseAtoms(mol, atom_feature_extractors);
    graph.node_features = node_features.real_valued_features;
    
    if (node_features.has_categorical) {
        graph.node_categorical_features = node_features.categorical_features;
        graph.node_categorical_num_classes = node_features.num_categorical_classes;
    }
    
    // Extract node types
    for (OpenBabel::OBAtomIterator atom = mol->BeginAtoms(); atom != mol->EndAtoms(); ++atom) {
        graph.node_types.push_back(GetAtomSymbol(*atom));
    }
    
    // Extract adjacency lists
    graph.adjacency_lists = MoleculeToAdjacencyLists(mol);
    
    // Store SMILES
    graph.smiles = MolToSmiles(mol);
    
    return graph;
}

std::vector<AtomFeatureExtractor*> GetDefaultAtomFeaturisers() {
    std::vector<AtomFeatureExtractor*> featurisers;
    featurisers.push_back(new AtomTypeFeatureExtractor());
    featurisers.push_back(new AtomDegreeFeatureExtractor());
    featurisers.push_back(new AtomChargeFeatureExtractor());
    featurisers.push_back(new AtomNumRadicalElectronsFeatureExtractor());
    featurisers.push_back(new AtomIsotopeFeatureExtractor());
    featurisers.push_back(new AtomMassFeatureExtractor());
    featurisers.push_back(new AtomValenceFeatureExtractor());
    featurisers.push_back(new AtomNumHydrogensFeatureExtractor());
    featurisers.push_back(new AtomIsAromaticFeatureExtractor());
    featurisers.push_back(new AtomRingInformationExtractor());
    return featurisers;
}

// Placeholder for canonical atom order computation
// Note: OpenBabel doesn't have a direct equivalent to RDKit's canonical ordering
std::vector<int> ComputeCanonicalAtomOrder(OpenBabel::OBMol* mol) {
    std::vector<int> order;
    // Simple identity ordering as placeholder
    for (unsigned int i = 0; i < mol->NumAtoms(); ++i) {
        order.push_back(i);
    }
    return order;
}

} // namespace molecule_generation
