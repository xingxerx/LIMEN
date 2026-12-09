"""LIMEN — A physics-aware compiler stack for translating classical
optimization problems into native quantum and analog substrates."""

from limen.core.compiler import (
    PhysicalEncoding,
    compile_lexicographic,
    default_hardware_graph,
)
from limen.core.ir import Interaction, LogicalGraph, Variable
from limen.frontends.pyqubo import from_pyqubo, from_qubo_dict
from limen.frontends.vrp import decode_routes, distance_matrix, from_vrp, vrp_qubo
from limen.validator.validator import ValidationResult, validate

__version__ = "0.10.0"

__all__ = [
    "Variable",
    "Interaction",
    "LogicalGraph",
    "PhysicalEncoding",
    "compile_lexicographic",
    "default_hardware_graph",
    "ValidationResult",
    "validate",
    "from_qubo_dict",
    "from_pyqubo",
    "vrp_qubo",
    "from_vrp",
    "decode_routes",
    "distance_matrix",
    "CoDesignResult",
    "run_codesign",
    "PortfolioResult",
    "compile_portfolio",
    "HamiltonianIR",
    "HamiltonianTerm",
    "SubstrateType",
    "from_physical_encoding",
    "CompilationCertificate",
    "certify_ising",
    "load_quera_calibration",
    "load_ibmq_calibration",
    "load_live_ibmq_calibration",
    "QuantumChannel",
    "TeleportationResult",
    "QKDResult",
    "EndToEndCertificate",
    "run_pipeline",
    "run_pipeline_from_plan",
    "run_route_request",
    "Tier",
    "BackendProfile",
    "RouteRequest",
    "RoutePlan",
    "DEFAULT_FLEET",
    "route",
    "generate_signing_key",
    "sign_json",
    "verify_json",
    "run_signed",
    "verify_receipt",
]



def __getattr__(name: str):
    if name in ("CoDesignResult", "run_codesign", "PortfolioResult", "compile_portfolio"):
        from limen.codesign import (
            CoDesignResult,
            PortfolioResult,
            compile_portfolio,
            run_codesign,
        )
        return {
            "CoDesignResult": CoDesignResult,
            "run_codesign": run_codesign,
            "PortfolioResult": PortfolioResult,
            "compile_portfolio": compile_portfolio,
        }[name]
    if name in ("HamiltonianIR", "HamiltonianTerm", "SubstrateType", "from_physical_encoding"):
        from limen.analog.hamiltonian import (
            HamiltonianIR,
            HamiltonianTerm,
            SubstrateType,
            from_physical_encoding,
        )
        return {
            "HamiltonianIR": HamiltonianIR,
            "HamiltonianTerm": HamiltonianTerm,
            "SubstrateType": SubstrateType,
            "from_physical_encoding": from_physical_encoding,
        }[name]
    if name in ("CompilationCertificate", "certify_ising"):
        from limen.analog.certificate import CompilationCertificate, certify_ising
        return {
            "CompilationCertificate": CompilationCertificate,
            "certify_ising": certify_ising,
        }[name]
    if name in ("load_quera_calibration", "load_ibmq_calibration", "load_live_ibmq_calibration"):
        from limen.analog.calibration_loader import (
            load_quera_calibration,
            load_ibmq_calibration,
            load_live_ibmq_calibration,
        )
        return {
            "load_quera_calibration": load_quera_calibration,
            "load_ibmq_calibration": load_ibmq_calibration,
            "load_live_ibmq_calibration": load_live_ibmq_calibration,
        }[name]
    if name in ("QuantumChannel", "TeleportationResult", "QKDResult"):
        from limen.communication.channel import (
            QuantumChannel,
            TeleportationResult,
            QKDResult,
        )
        return {
            "QuantumChannel": QuantumChannel,
            "TeleportationResult": TeleportationResult,
            "QKDResult": QKDResult,
        }[name]
    if name in (
        "EndToEndCertificate", "run_pipeline", "run_pipeline_from_plan",
        "run_route_request",
    ):
        from limen.pipeline import (
            EndToEndCertificate,
            run_pipeline,
            run_pipeline_from_plan,
            run_route_request,
        )
        return {
            "EndToEndCertificate": EndToEndCertificate,
            "run_pipeline": run_pipeline,
            "run_pipeline_from_plan": run_pipeline_from_plan,
            "run_route_request": run_route_request,
        }[name]
    if name in (
        "Tier", "BackendProfile", "RouteRequest", "RoutePlan", "DEFAULT_FLEET", "route",
    ):
        from limen.router import (
            DEFAULT_FLEET,
            BackendProfile,
            RoutePlan,
            RouteRequest,
            Tier,
            route,
        )
        return {
            "Tier": Tier,
            "BackendProfile": BackendProfile,
            "RouteRequest": RouteRequest,
            "RoutePlan": RoutePlan,
            "DEFAULT_FLEET": DEFAULT_FLEET,
            "route": route,
        }[name]
    if name in ("generate_signing_key", "sign_json", "verify_json"):
        from limen.security import generate_signing_key, sign_json, verify_json
        return {
            "generate_signing_key": generate_signing_key,
            "sign_json": sign_json,
            "verify_json": verify_json,
        }[name]
    if name in ("run_signed", "verify_receipt"):
        from limen.receipt import run_signed, verify_receipt
        return {
            "run_signed": run_signed,
            "verify_receipt": verify_receipt,
        }[name]
    raise AttributeError(f"module 'limen' has no attribute {name!r}")


