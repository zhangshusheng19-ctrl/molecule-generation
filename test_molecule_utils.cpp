/**
 * @file test_molecule_utils.cpp
 * @brief Test program for molecule utilities using OpenBabel
 */

#include <iostream>
#include <memory>
#include "molecule_utils.h"

int main() {
    std::cout << "=== Testing Molecule Utilities with OpenBabel ===" << std::endl;
    
    // Test 1: SMILES to molecule conversion
    std::cout << "\n--- Test 1: SMILES to Molecule ---" << std::endl;
    std::string smiles = "c1ccccc1";  // Benzene
    OpenBabel::OBMol* mol = molecule_generation::SmilesToMol(smiles);
    
    if (mol) {
        std::cout << "Successfully loaded molecule from SMILES: " << smiles << std::endl;
        std::cout << "Number of atoms: " << mol->NumAtoms() << std::endl;
        std::cout << "Number of bonds: " << mol->NumBonds() << std::endl;
    } else {
        std::cerr << "Failed to load molecule from SMILES: " << smiles << std::endl;
        return 1;
    }
    
    // Test 2: Convert back to SMILES
    std::cout << "\n--- Test 2: Molecule to SMILES ---" << std::endl;
    std::string output_smiles = molecule_generation::MolToSmiles(mol);
    std::cout << "Output SMILES: " << output_smiles << std::endl;
    
    // Test 3: Get atom symbols
    std::cout << "\n--- Test 3: Atom Symbols ---" << std::endl;
    for (OpenBabel::OBAtomIterator atom = mol->BeginAtoms(); atom != mol->EndAtoms(); ++atom) {
        std::string symbol = molecule_generation::GetAtomSymbol(*atom);
        std::cout << "Atom " << (*atom)->GetIdx() << ": " << symbol << std::endl;
    }
    
    // Test 4: Create default featurisers and build graph
    std::cout << "\n--- Test 4: Graph Featurisation ---" << std::endl;
    std::vector<molecule_generation::AtomFeatureExtractor*> featurisers = 
        molecule_generation::GetDefaultAtomFeaturisers();
    
    // Prepare metadata by iterating over atoms
    for (OpenBabel::OBAtomIterator atom = mol->BeginAtoms(); atom != mol->EndAtoms(); ++atom) {
        for (auto* featuriser : featurisers) {
            featuriser->PrepareMetadata(*atom);
        }
    }
    
    // Mark metadata as initialised
    for (auto* featuriser : featurisers) {
        featuriser->MarkMetadataInitialised();
    }
    
    // Print feature widths
    std::cout << "Feature extractor widths:" << std::endl;
    for (auto* featuriser : featurisers) {
        std::cout << "  " << featuriser->GetName() << ": " << featuriser->GetFeatureWidth() << std::endl;
    }
    
    // Build molecular graph
    molecule_generation::MolecularGraph graph = molecule_generation::MoleculeToGraph(mol, featurisers);
    
    std::cout << "\nGraph properties:" << std::endl;
    std::cout << "  Number of nodes: " << graph.node_features.size() << std::endl;
    std::cout << "  Feature dimension: " << (graph.node_features.empty() ? 0 : graph.node_features[0].size()) << std::endl;
    std::cout << "  Node types: ";
    for (const auto& type : graph.node_types) {
        std::cout << type << " ";
    }
    std::cout << std::endl;
    
    std::cout << "\nAdjacency lists by bond type:" << std::endl;
    const char* bond_type_names[] = {"SINGLE", "DOUBLE", "TRIPLE"};
    for (size_t i = 0; i < graph.adjacency_lists.size(); ++i) {
        std::cout << "  " << bond_type_names[i] << " bonds: " << graph.adjacency_lists[i].size() << std::endl;
        for (const auto& edge : graph.adjacency_lists[i]) {
            std::cout << "    (" << edge.first << ", " << edge.second << ")" << std::endl;
        }
    }
    
    // Test 5: Clean up featurisers
    std::cout << "\n--- Test 5: Cleanup ---" << std::endl;
    for (auto* featuriser : featurisers) {
        delete featuriser;
    }
    std::cout << "Featurisers cleaned up." << std::endl;
    
    // Clean up molecule
    delete mol;
    std::cout << "Molecule cleaned up." << std::endl;
    
    // Test 6: Try another molecule with different features
    std::cout << "\n--- Test 6: Ethanol (C-C-O) ---" << std::endl;
    std::string ethanol_smiles = "CCO";
    OpenBabel::OBMol* ethanol = molecule_generation::SmilesToMol(ethanol_smiles);
    
    if (ethanol) {
        std::cout << "Successfully loaded ethanol from SMILES: " << ethanol_smiles << std::endl;
        std::cout << "Number of atoms: " << ethanol->NumAtoms() << std::endl;
        
        // Create fresh featurisers for this molecule
        std::vector<molecule_generation::AtomFeatureExtractor*> ethanol_featurisers = 
            molecule_generation::GetDefaultAtomFeaturisers();
        
        // Prepare metadata
        for (OpenBabel::OBAtomIterator atom = ethanol->BeginAtoms(); atom != ethanol->EndAtoms(); ++atom) {
            for (auto* featuriser : ethanol_featurisers) {
                featuriser->PrepareMetadata(*atom);
            }
        }
        
        // Mark metadata as initialised
        for (auto* featuriser : ethanol_featurisers) {
            featuriser->MarkMetadataInitialised();
        }
        
        // Build graph
        molecule_generation::MolecularGraph ethanol_graph = molecule_generation::MoleculeToGraph(ethanol, ethanol_featurisers);
        
        std::cout << "Ethanol graph:" << std::endl;
        std::cout << "  Number of nodes: " << ethanol_graph.node_features.size() << std::endl;
        std::cout << "  Feature dimension: " << (ethanol_graph.node_features.empty() ? 0 : ethanol_graph.node_features[0].size()) << std::endl;
        std::cout << "  Node types: ";
        for (const auto& type : ethanol_graph.node_types) {
            std::cout << type << " ";
        }
        std::cout << std::endl;
        
        // Cleanup
        for (auto* featuriser : ethanol_featurisers) {
            delete featuriser;
        }
        delete ethanol;
    }
    
    std::cout << "\n=== All Tests Completed Successfully! ===" << std::endl;
    
    return 0;
}
