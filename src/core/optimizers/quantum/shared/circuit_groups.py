"""Circuits that differ in angles only, as one circuit with parameters.

A device compiles each circuit on its own and may put it on other qubits. Circuits that are compared with
each other, such as the settings of a Bell test or a circuit and its null, have to run on the same qubits
with the same gates. Here they become one template, which is compiled once, with the angles of each."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, Hashable, List, Sequence, Tuple


@dataclass(frozen=True)
class Group:
    """``members`` are places in the original list; ``values[k]`` holds the angles of member ``k``."""

    template: Any
    members: List[int]
    names: List[str]
    values: List[List[float]]

    def _bindings(self, compiled: Any) -> List[Dict[Any, float]]:
        by_name = {p.name: p for p in compiled.parameters}
        return [{by_name[n]: v for n, v in zip(self.names, row) if n in by_name} for row in self.values]

    def bound(self, compiled: Any) -> List[Any]:
        """The compiled template with the angles of every member. All have the same gates at the same places."""
        return [compiled.assign_parameters(angles) if angles else compiled for angles in self._bindings(compiled)]

    def inputs(self, compiled: Any, repeated: bool = False) -> Tuple[Any, List[str], List[List[float]]]:
        """The compiled template with one plain parameter for each angle that changes, and the values of every member.

        ``repeated``: a circuit without such an angle gets one with a constant value, so that its repeats are
        one program as well. No arithmetic is left to the provider."""
        from qiskit.circuit import Parameter, ParameterExpression

        def open_(angle: Any) -> bool:
            return isinstance(angle, ParameterExpression) and bool(angle.parameters)

        bindings = self._bindings(compiled)
        constant = repeated and not any(open_(p) for i in compiled.data for p in i.operation.params)
        circuit = compiled.copy_empty_like()
        circuit.global_phase = 0
        names: List[str] = []
        rows: List[List[float]] = [[] for _ in self.members]
        for instruction in compiled.data:
            operation, angles = instruction.operation, []
            for angle in operation.params:
                if open_(angle) or (constant and not names and isinstance(angle, Real)):
                    names.append(f"b{len(names)}")
                    for own, row in zip(bindings, rows):
                        row.append(float(angle.bind({p: own[p] for p in angle.parameters})) if open_(angle) else float(angle))
                    angle = Parameter(names[-1])
                angles.append(angle)
            if angles:
                operation = operation.copy()
                operation.params = angles
            circuit.append(operation, instruction.qubits, instruction.clbits)
        return circuit, names, rows


def _skeleton(circuit: Any) -> Hashable:
    """Gates and places without the angles. A gate with a matrix or another object in it matches only itself."""
    gates = []
    for instruction in circuit.data:
        operation = instruction.operation
        params = operation.params or ()
        kind = len(params) if all(isinstance(p, Real) for p in params) else id(operation)
        gates.append((operation.name, kind, getattr(operation, "ctrl_state", None),
                      tuple(circuit.find_bit(q).index for q in instruction.qubits),
                      tuple(circuit.find_bit(c).index for c in instruction.clbits)))
    return circuit.num_qubits, tuple((r.name, r.size) for r in circuit.cregs), tuple(gates)


def _template(circuits: Sequence[Any]) -> Tuple[Any, List[str], List[List[float]]]:
    """One circuit with a parameter wherever the angles of these circuits differ."""
    from qiskit.circuit import Parameter

    template = circuits[0].copy_empty_like()
    names: List[str] = []
    values: List[List[float]] = [[] for _ in circuits]
    for place, instruction in enumerate(circuits[0].data):
        operation = instruction.operation
        angles = [[float(p) for p in c.data[place].operation.params or ()] for c in circuits] if operation.params else [[]]
        if any(row != angles[0] for row in angles):
            operation = operation.copy()
            new = []
            for k in range(len(angles[0])):
                names.append(f"a{len(names):04d}")
                new.append(Parameter(names[-1]))
                for row, own in zip(angles, values):
                    own.append(row[k])
            operation.params = new
        template.append(operation, instruction.qubits, instruction.clbits)
    return template, names, values


def group(circuits: Sequence[Any]) -> List[Group]:
    """The circuits by what they have in common, in the order of the first member."""
    found: Dict[Hashable, List[int]] = {}
    for k, circuit in enumerate(circuits):
        found.setdefault(_skeleton(circuit), []).append(k)
    out = []
    for members in found.values():
        if len(members) == 1:
            out.append(Group(circuits[members[0]], members, [], [[]]))
        else:
            template, names, values = _template([circuits[k] for k in members])
            out.append(Group(template, members, names, values))
    return out
