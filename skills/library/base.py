from abc import ABC, abstractmethod


class Skill(ABC):
    """
    defines skill format and required methods 
    """
    name: str
    token_id: int

    @abstractmethod
    def parameters(self) -> dict[str, type]: ...

    @abstractmethod
    def target_token(self, obs, params) -> int: ...

    @abstractmethod
    def prerequisite_guards(self, obs) -> list: ...

    @abstractmethod
    def preconditions_met(self, obs) -> bool: ...

    @abstractmethod
    def is_done(self, obs) -> bool: ...

    @abstractmethod
    def add_effects(self) -> list[str]: ...

    @abstractmethod
    def delete_effects(self) -> list[str]: ...

    @abstractmethod
    def lvl1_hard_gates(self, trajectory, obs) -> bool: ...

    @abstractmethod
    def lvl2_progress_metric(self, trajectory, obs) -> list[float]: ...

    @abstractmethod
    def code_signature(self) -> str: ...

    # PDDL
    def pddl_action_template(self) -> str:
        """
        Auto-gens PDDL action schema from this skill's
        parameters, preconditions, add_effects, and delete_effects
        """
        params = " ".join(
            f"?{name} - {typ.__name__}" for name, typ in self.parameters().items()
        )
        preconds = " ".join(f"({p})" for p in self.pddl_preconditions())
        adds = " ".join(f"({e})" for e in self.add_effects())
        dels = " ".join(f"(not ({e}))" for e in self.delete_effects())

        return (
            f"(:action {self.name}\n"
            f"    :parameters ({params})\n"
            f"    :precondition (and {preconds})\n"
            f"    :effect (and {adds} {dels})\n"
            f")"
        )

    @abstractmethod
    def pddl_preconditions(self) -> list[str]:
        """Return preconditions as PDDL-format strings.
        Separate from preconditions_met() which operates on observations.
        e.g., ['near ?r ?b', 'done_ApproachBox ?r ?b']"""
        ...
