import os
import sys
import json
import subprocess
import tempfile
from typing import Dict, Any
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.llm_client import get_llm

class ExperimentCodeArtifact(BaseModel):
    filename: str = Field(description="Clean Python filename, e.g., experiment_baseline.py")
    dependencies: list[str] = Field(description="Standard Python libraries used, e.g., ['numpy', 'scikit-learn']")
    explanation: str = Field(description="Brief explanation of how this runnable prototype tests the research hypothesis")
    python_code: str = Field(description="Complete, self-contained, runnable Python script using synthetic benchmark data")

def execute_python_sandbox(code: str, timeout_sec: int = 20) -> Dict[str, Any]:
    """
    Runs the generated Python experiment script in an isolated temporary file
    and captures stdout, stderr, and exit status so only verified runnable code is returned.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name

    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec
        )
        return {
            "success": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip()
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout_sec} seconds."
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def generate_and_verify_code(proposal: Dict[str, Any], max_retries: int = 2) -> Dict[str, Any]:
    """
    Generates a runnable Python prototype for the research proposal, runs it in the sandbox,
    and automatically self-corrects if any runtime error occurs.
    """
    coder_llm = get_llm(fast_mode=False, temperature=0.2).with_structured_output(
        ExperimentCodeArtifact, method="json_mode"
    )

    error_feedback = "None"
    artifact_dict: Dict[str, Any] = {}
    exec_result: Dict[str, Any] = {}

    for attempt in range(1, max_retries + 1):
        prompt = f"""You are a Research Software Engineer.
Write a complete, self-contained, runnable Python prototype that implements and benchmarks the core idea in this research proposal:
{json.dumps(proposal, indent=2)}

Previous Sandbox Error (fix this if present):
{error_feedback}

Strict Requirements:
1. Use ONLY Python standard library, `numpy`, and `scikit-learn` (do NOT require external files, internet downloads, or PyTorch/TensorFlow).
2. Generate realistic synthetic benchmark data inside the script so it runs standalone in under 5 seconds.
3. Compare a Baseline model vs. the Proposed model and print clear quantitative metrics (e.g., Accuracy, F1-score, Privacy/Noise trade-off, or Silhouette Score) to stdout.
4. Return ONLY a valid JSON object matching this exact schema:
{{
  "filename": "experiment_baseline.py",
  "dependencies": ["numpy", "scikit-learn"],
  "explanation": "string",
  "python_code": "complete valid python code string"
}}
"""
        artifact: ExperimentCodeArtifact = coder_llm.invoke(prompt)
        artifact_dict = artifact.model_dump()

        exec_result = execute_python_sandbox(artifact_dict["python_code"])
        if exec_result["success"]:
            break
        error_feedback = exec_result["stderr"]

    return {
        "artifact": artifact_dict,
        "execution": exec_result
    }

if __name__ == "__main__":
    sample_proposal = {
        "proposed_title": "Privacy-Preserving Multi-Objective Representation Learning with Adaptive Clustering for Emotion Recognition",
        "hypothesis": "Adding calibrated Gaussian noise to latent representations before adaptive clustering preserves emotion classification accuracy while reducing reconstruction leakage.",
        "proposed_architecture": "MLP Encoder-Decoder bottleneck with Gaussian DP noise injection followed by K-Means / Decision Tree emotion classifier."
    }

    print("Generating & executing Python experiment prototype in sandbox...")
    output = generate_and_verify_code(sample_proposal)

    print(f"\n[SUCCESS] Sandbox Execution Passed: {output['execution']['success']}")
    print("\n[LIVE EXPERIMENT STDOUT]:")
    print(output["execution"]["stdout"])