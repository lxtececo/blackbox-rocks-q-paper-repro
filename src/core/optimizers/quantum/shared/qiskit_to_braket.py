"""
Qiskit ↔ Amazon Braket transpile shim.

Used by the Rigetti / IQM Braket adapters to execute Qiskit-built BF-DCQO
circuits natively on the Braket LocalSimulator (and, in future, AWS QPUs)
without depending on the heavy `qiskit-braket-provider` package.

Coverage: every gate emitted by ``_build_bfdcqo_circuit`` plus the standard
single-qubit / two-qubit set used elsewhere in the project.

Bit-ordering note
-----------------
Braket strings list qubit 0 on the **left** (big-endian); Qiskit lists
qubit 0 on the **right** (little-endian). The downstream BF-DCQO sample
loop iterates over bitstrings with ``for b in reversed(bitstring)`` and
therefore expects the Qiskit convention. ``run_braket_circuit`` returns
counts already converted to Qiskit ordering so call sites stay unchanged.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Dict

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - type-only import
    from qiskit import QuantumCircuit


# Gates that are no-ops in the Braket builder (final measurements happen
# implicitly when ``device.run`` collects samples).
_SKIP_GATES = {"measure", "barrier", "reset", "delay"}


def _angle(value: Any) -> Any:
    """A number, or the free parameter of the same name for an angle that is still open."""
    if getattr(value, "parameters", None):
        from braket.circuits import FreeParameter

        return FreeParameter(value.name)
    return float(value)


def qiskit_to_braket(qc: "QuantumCircuit") -> Any:
    """Translate a Qiskit ``QuantumCircuit`` into a ``braket.circuits.Circuit``.

    Supports the gate set used by BF-DCQO (``h``, ``rx``, ``ry``, ``rz``,
    ``rzz``, ``cx``/``cnot``, ``cz``, ``swap``, plus Pauli + measure_all).

    Raises:
        NotImplementedError: when the circuit contains a gate the shim does
            not yet handle. The caller is expected to fall back to an Aer
            simulator path (logged as a warning by the adapter).
    """
    from braket.circuits import Circuit  # local import - heavy SDK

    bk = Circuit()

    for instr in qc.data:
        op = instr.operation
        qubits = [qc.find_bit(q).index for q in instr.qubits]
        name = op.name.lower()

        if name in _SKIP_GATES:
            continue

        if name == "h":
            bk.h(qubits[0])
        elif name == "x":
            bk.x(qubits[0])
        elif name == "y":
            bk.y(qubits[0])
        elif name == "z":
            bk.z(qubits[0])
        elif name == "s":
            bk.s(qubits[0])
        elif name == "sdg":
            bk.si(qubits[0])
        elif name == "t":
            bk.t(qubits[0])
        elif name == "tdg":
            bk.ti(qubits[0])
        elif name == "rx":
            bk.rx(qubits[0], _angle(op.params[0]))
        elif name == "ry":
            bk.ry(qubits[0], _angle(op.params[0]))
        elif name == "rz":
            bk.rz(qubits[0], _angle(op.params[0]))
        elif name in ("cx", "cnot"):
            bk.cnot(qubits[0], qubits[1])
        elif name == "cz":
            bk.cz(qubits[0], qubits[1])
        elif name == "swap":
            bk.swap(qubits[0], qubits[1])
        elif name == "rzz":
            # RZZ(θ) ≡ CNOT · (I ⊗ RZ(θ)) · CNOT
            theta = float(op.params[0])
            bk.cnot(qubits[0], qubits[1])
            bk.rz(qubits[1], theta)
            bk.cnot(qubits[0], qubits[1])
        elif name == "rxx":
            # RXX(θ) ≡ H⊗H · RZZ(θ) · H⊗H
            theta = float(op.params[0])
            bk.h(qubits[0]).h(qubits[1])
            bk.cnot(qubits[0], qubits[1])
            bk.rz(qubits[1], theta)
            bk.cnot(qubits[0], qubits[1])
            bk.h(qubits[0]).h(qubits[1])
        elif name == "ryy":
            # RYY(θ) ≡ Sdg⊗Sdg · H⊗H · RZZ(θ) · H⊗H · S⊗S
            theta = float(op.params[0])
            bk.si(qubits[0]).si(qubits[1])
            bk.h(qubits[0]).h(qubits[1])
            bk.cnot(qubits[0], qubits[1])
            bk.rz(qubits[1], theta)
            bk.cnot(qubits[0], qubits[1])
            bk.h(qubits[0]).h(qubits[1])
            bk.s(qubits[0]).s(qubits[1])
        elif name == "u" or name == "u3":
            # U(θ, φ, λ) = RZ(φ) · RY(θ) · RZ(λ)  (Qiskit U3 convention)
            theta, phi, lam = (float(p) for p in op.params[:3])
            bk.rz(qubits[0], lam)
            bk.ry(qubits[0], theta)
            bk.rz(qubits[0], phi)
        elif name == "u1" or name == "p":
            bk.rz(qubits[0], float(op.params[0]))
        elif name == "u2":
            phi, lam = (float(p) for p in op.params[:2])
            bk.rz(qubits[0], lam)
            bk.ry(qubits[0], math.pi / 2)
            bk.rz(qubits[0], phi)
        else:
            raise NotImplementedError(
                f"qiskit_to_braket: gate '{op.name}' not supported by the shim"
            )

    return bk


def run_braket_circuit(
    qc: "QuantumCircuit",
    shots: int,
    device: Any | None = None,
) -> Dict[str, int]:
    """Translate ``qc`` to Braket and execute on ``device`` (default LocalSimulator).

    Returns a counts dict in Qiskit bitstring convention so it plugs directly
    into existing BF-DCQO post-processing.
    """
    from braket.devices import LocalSimulator

    bk_circ = qiskit_to_braket(qc)
    sim = device if device is not None else LocalSimulator(backend="braket_sv")

    logger.info(
        "[Braket] Executing translated Qiskit circuit on %s (qubits=%d, shots=%d)",
        getattr(sim, "name", type(sim).__name__),
        qc.num_qubits,
        shots,
    )
    task = sim.run(bk_circ, shots=shots)
    bk_counts = task.result().measurement_counts

    # Convert Braket (qubit-0-left) → Qiskit (qubit-0-right) ordering
    return {bitstr[::-1]: int(count) for bitstr, count in bk_counts.items()}
