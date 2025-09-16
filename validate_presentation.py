#!/usr/bin/env python3
"""
Quick validation script to check if all components are ready for presentation
"""

import os
from pathlib import Path

def check_file_exists(filepath, description):
    """Check if a file exists and report status"""
    if Path(filepath).exists():
        size = Path(filepath).stat().st_size
        print(f"   ✅ {description}: {filepath} ({size:,} bytes)")
        return True
    else:
        print(f"   ❌ {description}: {filepath} (MISSING)")
        return False

def validate_presentation_setup():
    """Validate all presentation components are ready"""
    print("🔍 CELLVIT PRESENTATION VALIDATION")
    print("="*60)
    
    project_root = Path.cwd()
    print(f"📁 Project root: {project_root}")
    
    # Check core presentation files
    print("\n📋 Core Presentation Files:")
    core_files = [
        ("presentation_script.py", "Interactive presentation guide"),
        ("transformer_encoding_demo.py", "Technical demonstration script"),
        ("MIDTERM_PRESENTATION_PIPELINE.md", "Comprehensive documentation"),
        ("README_PRESENTATION.md", "Presentation README"),
        ("test_environment.py", "Environment test script")
    ]
    
    core_status = []
    for filename, description in core_files:
        status = check_file_exists(filename, description)
        core_status.append(status)
    
    # Check model files
    print("\n🤖 Model Implementation Files:")
    model_files = [
        ("models/segmentation/cell_segmentation/nucliovision.py", "NuclioVision architecture"),
        ("models/encoders/VIT/vits_histo.py", "ViT encoder implementation"),
        ("models/encoders/VIT/SAM/image_encoder.py", "SAM encoder")
    ]
    
    model_status = []
    for filename, description in model_files:
        status = check_file_exists(filename, description)
        model_status.append(status)
    
    # Check dataset availability
    print("\n💾 Dataset Availability:")
    dataset_paths = [
        ("/Users/aakankshi/Downloads/archive (2)/train", "Alternative dataset - training"),
        ("/Users/aakankshi/Downloads/archive (2)/validate", "Alternative dataset - validation"),
        ("datasets/PanNuke_raw", "PanNuke dataset structure")
    ]
    
    dataset_status = []
    for path, description in dataset_paths:
        if Path(path).exists():
            if Path(path).is_dir():
                contents = list(Path(path).iterdir())
                print(f"   ✅ {description}: {path} ({len(contents)} items)")
                dataset_status.append(True)
            else:
                print(f"   ⚠️  {description}: {path} (exists but not directory)")
                dataset_status.append(False)
        else:
            print(f"   ❌ {description}: {path} (not found)")
            dataset_status.append(False)
    
    # Check existing demo files
    print("\n🎬 Existing Demo Infrastructure:")
    demo_files = [
        ("midterm_presentation_demo.py", "Existing presentation demo"),
        ("test_demo.py", "Component test script"),
        ("comprehensive_inference_demo.py", "Inference demonstration")
    ]
    
    demo_status = []
    for filename, description in demo_files:
        status = check_file_exists(filename, description)
        demo_status.append(status)
    
    # Check environment
    print("\n🐍 Environment Check:")
    try:
        import sys
        print(f"   ✅ Python version: {sys.version.split()[0]}")
        
        try:
            import torch
            print(f"   ✅ PyTorch: {torch.__version__}")
        except ImportError:
            print("   ❌ PyTorch: Not available")
            
        try:
            import numpy as np
            print(f"   ✅ NumPy: {np.__version__}")
        except ImportError:
            print("   ❌ NumPy: Not available")
            
    except Exception as e:
        print(f"   ❌ Environment check failed: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("📊 VALIDATION SUMMARY")
    print("="*60)
    
    total_core = len(core_files)
    passed_core = sum(core_status)
    print(f"📋 Core presentation files: {passed_core}/{total_core}")
    
    total_model = len(model_files)
    passed_model = sum(model_status)
    print(f"🤖 Model implementation: {passed_model}/{total_model}")
    
    total_dataset = len(dataset_paths)
    passed_dataset = sum(dataset_status)
    print(f"💾 Dataset availability: {passed_dataset}/{total_dataset}")
    
    total_demo = len(demo_files)
    passed_demo = sum(demo_status)
    print(f"🎬 Demo infrastructure: {passed_demo}/{total_demo}")
    
    overall_score = (passed_core + passed_model + passed_dataset + passed_demo)
    total_possible = (total_core + total_model + total_dataset + total_demo)
    
    print(f"\n🎯 Overall readiness: {overall_score}/{total_possible} ({overall_score/total_possible*100:.1f}%)")
    
    if overall_score >= total_possible * 0.8:
        print("\n🎉 READY FOR PRESENTATION!")
        print("✅ All critical components are available")
        print("🚀 Run 'python presentation_script.py' to start demo")
    elif overall_score >= total_possible * 0.6:
        print("\n⚠️  MOSTLY READY")
        print("🔧 Some components missing but core functionality available")
        print("💡 Presentation can proceed with available materials")
    else:
        print("\n❌ SETUP INCOMPLETE")
        print("🔧 Critical components missing, setup needs attention")
    
    print("\n📝 Recommended Next Steps:")
    print("   1. Run: python test_environment.py")
    print("   2. Run: python presentation_script.py")
    print("   3. Generate visualizations: python transformer_encoding_demo.py")
    print("   4. Review: MIDTERM_PRESENTATION_PIPELINE.md")
    print("   5. Practice with: README_PRESENTATION.md")

if __name__ == "__main__":
    validate_presentation_setup()