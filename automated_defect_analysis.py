# -*- coding: mbcs -*-
"""
================================================================================
Automated FEA Pipeline for Defect-Driven Fatigue Analysis
Author: Pouria Mohammad

Philosophy: Physical laboratory testing is resource-limited. By automating 
numerical workflows, we can generate the massive datasets required to train 
probabilistic and Physics-Informed Machine Learning (PINN) models, bypassing 
hardware bottlenecks and democratizing advanced materials research.
================================================================================
"""

from part import *
from material import *
from section import *
from assembly import *
from step import *
from interaction import *
from load import *
from mesh import *
from optimization import *
from job import *
from sketch import *
from visualization import *
from odbAccess import *
import csv
import os
import sys

def create_and_run_model(plate_length, plate_width, defect_radius, applied_stress):
    model_name = 'Defect_Morphology_Sim'
    part_name = 'Base_Plate'
    
    print("\n[INFO] Initializing parametric model for defect radius: " + str(defect_radius))
    
    # 1. Create Model and Sketch
    myModel = mdb.models.changeKey(fromName='Model-1', toName=model_name)
    if model_name not in mdb.models:
        myModel = mdb.Model(name=model_name)
    else:
        myModel = mdb.models[model_name]

    s = myModel.ConstrainedSketch(name='profile', sheetSize=200.0)
    
    # Draw Plate
    s.rectangle(point1=(0.0, 0.0), point2=(plate_length, plate_width))
    # Draw Defect (Simulating a morphological pore from Additive Manufacturing)
    s.CircleByCenterPerimeter(center=(plate_length/2.0, plate_width/2.0), 
                              point1=(plate_length/2.0 + defect_radius, plate_width/2.0))
    
    p = myModel.Part(name=part_name, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    p.BaseShell(sketch=s)
    
    # 2. Material Definition
    # Drawing from non-linear mechanics of metallic glasses, capturing plastic 
    # flow transitions around the defect is critical for accurate ML training.
    mat = myModel.Material(name='Metal_Alloy_NonLinear')
    mat.Elastic(table=((200000.0, 0.3), ))
    mat.Plastic(table=((250.0, 0.0), (400.0, 0.1))) 
    
    # Robust Geometric Face Selection (Avoids macro 'mask' errors during parametric loops)
    faces = p.faces.getByBoundingBox(xMin=-0.1, yMin=-0.1, xMax=plate_length+0.1, yMax=plate_width+0.1)
    region = regionToolset.Region(faces=faces)
    
    myModel.HomogeneousSolidSection(name='Plate_Section', material='Metal_Alloy_NonLinear', thickness=1.0)
    p.SectionAssignment(region=region, sectionName='Plate_Section')
    
    # 3. Assembly and Step
    a = myModel.rootAssembly
    a.Instance(name='Plate_Inst', part=p, dependent=ON)
    myModel.StaticStep(name='Tensile_Load', previous='Initial', nlgeom=ON)
    
    # 4. Boundary Conditions and Loads
    left_edge = a.instances['Plate_Inst'].edges.getByBoundingBox(xMin=-0.1, xMax=0.1)
    a.Set(edges=left_edge, name='Fixed_Edge')
    myModel.DisplacementBC(name='Fix_Left', createStepName='Initial', 
                           region=a.sets['Fixed_Edge'], u1=SET, u2=SET, ur3=UNSET)
    
    right_edge = a.instances['Plate_Inst'].edges.getByBoundingBox(xMin=plate_length-0.1, xMax=plate_length+0.1)
    surface = a.Surface(side1Edges=right_edge, name='Load_Surface')
    myModel.SurfaceTraction(name='Tension', createStepName='Tensile_Load', 
                            region=surface, magnitude=applied_stress, directionVector=(1.0, 0.0, 0.0))
    
    # 5. Meshing
    # Fine integration points are required near the defect geometry. This ensures 
    # topological features are fully resolved before feeding into the ML pipeline.
    elemType1 = mesh.ElemType(elemCode=CPS4R, elemLibrary=STANDARD)
    p.setElementType(regions=region, elemTypes=(elemType1, ))
    p.seedPart(size=defect_radius*0.5, deviationFactor=0.1, minSizeFactor=0.1)
    p.generateMesh()
    
    # 6. Job Execution
    job_name = 'Job_Defect_R' + str(defect_radius).replace('.', '_')
    mdb.Job(name=job_name, model=model_name, numCpus=4, multiprocessingMode=DEFAULT)
    
    print("[INFO] Submitting job: " + job_name + " to solver...")
    mdb.jobs[job_name].submit(consistencyChecking=OFF)
    mdb.jobs[job_name].waitForCompletion()
    print("[SUCCESS] Solver completed for " + job_name)
    
    return job_name

def extract_stress_data(job_name):
    # 7. Automated Post-Processing (Bridging Abaqus to Python Data Science Stack)
    print("[INFO] Extracting nodal integration data from ODB...")
    odb_path = job_name + '.odb'
    if not os.path.exists(odb_path):
        print("[ERROR] ODB file not found. Simulation may have aborted.")
        return
        
    odb = openOdb(path=odb_path)
    
    # Explicitly calling the step name to ensure compatibility across Abaqus Python 2 and 3
    step = odb.steps['Tensile_Load']
    last_frame = step.frames[-1]
    
    stress_field = last_frame.fieldOutputs['S']
    mises_stress = stress_field.getScalarField(invariant=MISES)
    
    output_data = []
    for value in mises_stress.values:
        output_data.append([value.elementLabel, value.integrationPoint, value.data])
        
    csv_filename = job_name + '_StressData.csv'
    
    # File handling compatible with both Py2 and Py3
    mode = 'w' if sys.version_info.major == 3 else 'wb'
    with open(csv_filename, mode) as f:
        writer = csv.writer(f)
        writer.writerow(['Element_Label', 'Int_Point', 'Mises_Stress'])
        writer.writerows(output_data)
        
    odb.close()
    print("[SUCCESS] ML dataset generated: " + csv_filename)

if name == "main":
    # Parametric sweep: generating a dataset across varying defect topologies
    print("=== P. Mohammad: Automated FEA Pipeline Initialized ===")
    radii = [2.0, 3.0, 4.0]
    for r in radii:
        completed_job = create_and_run_model(plate_length=50.0, plate_width=50.0, defect_radius=r, applied_stress=150.0)
        extract_stress_data(completed_job)
    print("=== Pipeline Complete. Data ready for ML ingestion. ===")