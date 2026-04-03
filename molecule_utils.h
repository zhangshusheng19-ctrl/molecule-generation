/**
 * @file molecule_utils.h
 * @brief Header file for molecule utilities using OpenBabel
 * 
 * This file provides C++ wrappers around OpenBabel for molecule handling,
 * atom feature extraction, and graph representation similar to the Python
 * rdkit_helpers.py and molecule_dataset_utils.py files.
 */

#ifndef MOLECULE_UTILS_H
#define MOLECULE_UTILS_H

#include <openbabel/mol.h>
#include <openbabel/atom.h>
#include <openbabel/bond.h>
#include <openbabel/format.h>
#include <openbabel/obconversion.h>

#include <string>
#include <vector>
#include <map>
#include <cstdint>

namespace molecule_generation {

// Bond type enumeration matching the Python BOND_DICT
enum class BondType : int {
    SINGLE = 0,
    DOUBLE = 1,
    TRIPLE = 2,
    INVALID = -1
};

// Structure to hold node features (similar to NodeFeatures NamedTuple)
struct NodeFeatures {
    std::vector<std::vector<float>> real_valued_features;
    std::vector<int> categorical_features;
    int num_categorical_classes;
    bool has_categorical;
    
    NodeFeatures() : num_categorical_classes(0), has_categorical(false) {}
};

// Structure to hold graph representation
struct MolecularGraph {
    std::vector<std::vector<float>> node_features;
    std::vector<int> node_categorical_features;
    int node_categorical_num_classes;
    std::vector<std::string> node_types;
    std::vector<std::vector<std::pair<int, int>>> adjacency_lists; // [bond_type][edges]
    std::string smiles;
    
    MolecularGraph() : node_categorical_num_classes(0) {}
};

// Feature type enumeration (matching Python FeatureType Enum)
enum class FeatureType {
    CategoryId = 1,
    BoolValue = 2,
    PositiveNumber = 3,
    Other = 4
};

// Base class for atom feature extractors (abstract class matching Python AtomFeatureExtractor)
class AtomFeatureExtractor {
public:
    virtual ~AtomFeatureExtractor() = default;
    
    virtual std::string GetName() const = 0;
    virtual FeatureType GetFeatureType() const = 0;
    virtual int GetFeatureWidth() const = 0;
    virtual std::vector<float> Featurise(OpenBabel::OBAtom* atom) = 0;
    virtual void PrepareMetadata(OpenBabel::OBAtom* atom) = 0;
    virtual bool IsMetadataInitialised() const = 0;
    virtual void MarkMetadataInitialised() = 0;
    
    // Get masked features (for unknown/padding atoms)
    virtual std::vector<float> GetMaskedFeatures() const;
};

// Atom type feature extractor (matching Python AtomTypeFeatureExtractor)
class AtomTypeFeatureExtractor : public AtomFeatureExtractor {
private:
    std::map<std::string, int> atom_type_vocabulary;
    std::map<int, std::string> index_to_atom_type;
    bool metadata_initialised;
    
public:
    AtomTypeFeatureExtractor();
    
    std::string GetName() const override { return "AtomType"; }
    FeatureType GetFeatureType() const override { return FeatureType::CategoryId; }
    int GetFeatureWidth() const override;
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override;
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override;
    
    // Additional methods
    int TypeNameToIndex(const std::string& type_name) const;
    std::vector<float> FeaturiseTypeName(const std::string& type_name) const;
    const std::map<int, std::string>& GetIndexToAtomTypeMap() const { return index_to_atom_type; }
};

// Atom degree feature extractor (matching Python AtomDegreeFeatureExtractor)
class AtomDegreeFeatureExtractor : public AtomFeatureExtractor {
private:
    bool encode_as_onehot;
    int min_known_degree;
    int max_known_degree;
    bool metadata_initialised;
    
public:
    AtomDegreeFeatureExtractor(bool encode_as_onehot = false);
    
    std::string GetName() const override { return "Degree"; }
    FeatureType GetFeatureType() const override;
    int GetFeatureWidth() const override;
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override;
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom charge feature extractor (matching Python AtomChargeFeatureExtractor)
class AtomChargeFeatureExtractor : public AtomFeatureExtractor {
private:
    bool encode_as_onehot;
    int min_known_charge;
    int max_known_charge;
    bool metadata_initialised;
    
public:
    AtomChargeFeatureExtractor(bool encode_as_onehot = false);
    
    std::string GetName() const override { return "Charge"; }
    FeatureType GetFeatureType() const override;
    int GetFeatureWidth() const override;
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override;
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom radical electrons feature extractor
class AtomNumRadicalElectronsFeatureExtractor : public AtomFeatureExtractor {
private:
    bool encode_as_onehot;
    int min_known_num;
    int max_known_num;
    bool metadata_initialised;
    
public:
    AtomNumRadicalElectronsFeatureExtractor(bool encode_as_onehot = false);
    
    std::string GetName() const override { return "NumRadicalElectrons"; }
    FeatureType GetFeatureType() const override;
    int GetFeatureWidth() const override;
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override;
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom isotope feature extractor
class AtomIsotopeFeatureExtractor : public AtomFeatureExtractor {
private:
    bool metadata_initialised;
    
public:
    AtomIsotopeFeatureExtractor();
    
    std::string GetName() const override { return "Isotope"; }
    FeatureType GetFeatureType() const override { return FeatureType::PositiveNumber; }
    int GetFeatureWidth() const override { return 1; }
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override { metadata_initialised = true; }
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom mass feature extractor
class AtomMassFeatureExtractor : public AtomFeatureExtractor {
private:
    bool metadata_initialised;
    
public:
    AtomMassFeatureExtractor();
    
    std::string GetName() const override { return "Mass"; }
    FeatureType GetFeatureType() const override { return FeatureType::PositiveNumber; }
    int GetFeatureWidth() const override { return 1; }
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override { metadata_initialised = true; }
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom valence feature extractor
class AtomValenceFeatureExtractor : public AtomFeatureExtractor {
private:
    bool metadata_initialised;
    
public:
    AtomValenceFeatureExtractor();
    
    std::string GetName() const override { return "Valence"; }
    FeatureType GetFeatureType() const override { return FeatureType::PositiveNumber; }
    int GetFeatureWidth() const override { return 1; }
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override { metadata_initialised = true; }
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom number of hydrogens feature extractor
class AtomNumHydrogensFeatureExtractor : public AtomFeatureExtractor {
private:
    bool metadata_initialised;
    
public:
    AtomNumHydrogensFeatureExtractor();
    
    std::string GetName() const override { return "NumHydrogens"; }
    FeatureType GetFeatureType() const override { return FeatureType::PositiveNumber; }
    int GetFeatureWidth() const override { return 1; }
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override { metadata_initialised = true; }
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom is aromatic feature extractor
class AtomIsAromaticFeatureExtractor : public AtomFeatureExtractor {
private:
    bool metadata_initialised;
    
public:
    AtomIsAromaticFeatureExtractor();
    
    std::string GetName() const override { return "IsAromatic"; }
    FeatureType GetFeatureType() const override { return FeatureType::BoolValue; }
    int GetFeatureWidth() const override { return 1; }
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override { metadata_initialised = true; }
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Atom ring information extractor
class AtomRingInformationExtractor : public AtomFeatureExtractor {
private:
    bool encode_ring_sizes;
    bool metadata_initialised;
    
public:
    static constexpr int MIN_RING_SIZE_TO_CONSIDER = 3;
    static constexpr int MAX_RING_SIZE_TO_CONSIDER = 15;
    
    AtomRingInformationExtractor(bool encode_ring_sizes = true);
    
    std::string GetName() const override { return "RingInformation"; }
    FeatureType GetFeatureType() const override;
    int GetFeatureWidth() const override;
    std::vector<float> Featurise(OpenBabel::OBAtom* atom) override;
    void PrepareMetadata(OpenBabel::OBAtom* atom) override { metadata_initialised = true; }
    bool IsMetadataInitialised() const override { return metadata_initialised; }
    void MarkMetadataInitialised() override { metadata_initialised = true; }
};

// Helper functions (matching rdkit_helpers.py)
std::string GetAtomSymbol(OpenBabel::OBAtom* atom);
std::string GetTrueSymbol(const std::string& symbol);
int GetChargeFromSymbol(const std::string& symbol);
OpenBabel::OBAtom* InitialiseAtomFromSymbol(const std::string& symbol);
std::vector<int> ComputeCanonicalAtomOrder(OpenBabel::OBMol* mol);

// Main conversion function (matching molecule_to_graph in molecule_dataset_utils.py)
MolecularGraph MoleculeToGraph(
    OpenBabel::OBMol* mol,
    std::vector<AtomFeatureExtractor*>& atom_feature_extractors
);

// Convert SMILES to OBMol
OpenBabel::OBMol* SmilesToMol(const std::string& smiles);

// Convert OBMol to SMILES
std::string MolToSmiles(OpenBabel::OBMol* mol);

// Convert molecule to adjacency lists (matching molecule_to_adjacency_lists)
std::vector<std::vector<std::pair<int, int>>> MoleculeToAdjacencyLists(OpenBabel::OBMol* mol);

// Get default atom featurisers (matching get_default_atom_featurisers)
std::vector<AtomFeatureExtractor*> GetDefaultAtomFeaturisers();

// Featurise atoms (matching featurise_atoms)
NodeFeatures FeaturiseAtoms(
    OpenBabel::OBMol* mol,
    std::vector<AtomFeatureExtractor*>& atom_feature_extractors
);

// Kekulize molecule if needed
bool NeedKekulize(OpenBabel::OBMol* mol);
void KekulizeIfNeeded(OpenBabel::OBMol* mol);

} // namespace molecule_generation

#endif // MOLECULE_UTILS_H
