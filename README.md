# Physics-Informed Data Pipeline: Defect & Fatigue Analysis

## The Challenge
Modern Physics-Informed Machine Learning (PINN) and Bayesian networks are notoriously data-hungry. While physical laboratory testing (like FIB-DIC or micro-CT scanning) provides essential ground truth, it is resource-constrained and cannot scale to map massive parameter spaces of complex defect morphologies (e.g., pore angularity and eccentricity in Additive Manufacturing).

## The Solution
This repository contains automated Python API scripts for Abaqus designed to bridge the gap between fundamental solid mechanics and advanced data science. By fully automating the numerical workflow, we bypass physical resource limits to rapidly generate the large-scale, high-fidelity datasets required to train predictive fatigue models.

## Core Features
* Automated Topology Generation: Parametrically sketches and extrudes deformable bodies containing structural defects.
* Non-Linear Flow Mechanics: Implements elastoplastic material definitions to accurately capture yielding and non-linear transitions at stress concentration sites.
* GUI-Free Execution: Dynamically meshes, submits jobs to multi-core clusters, and runs entirely via the command line to maximize HPC efficiency.
* Direct-to-ML Extraction: Bypasses the Abaqus viewer to parse .odb files directly, extracting local Mises stress and strain invariants at integration points. The output is cleanly formatted into .csv files, ready for immediate ingestion by XGBoost/Random Forest pipelines and SHAP interpretability mapping.

## Why this matters
By utilizing these automated frameworks, we ensure that AI models in solid mechanics do not become opaque algorithmic "black boxes." Instead, we generate enough robust numerical data to explicitly trace failure predictions back to underlying topological features. 

## Contact
Pouria Mohammad Computational Materials Engineer  
* [LinkedIn](https://linkedin.com/in/pouria-mohammad)
