from abc import ABC, abstractmethod


class Guard(ABC):
    """
    Guards are pre-execution checks run before a skill is attempted.
    ! IMP: They return True if the condition they check is blocking (i.e. the guard fires)
    """

    @abstractmethod
    def check(self, obs) -> bool:
        """
        Returns True if the guard condition is triggered (something is blocking).
        Returns False if the path is clear.
        """
        ...

    @abstractmethod
    def description(self) -> str:
        """
        Human-readable description of what this guard checks.
        Used by the escalation logic to report to the VLM why a skill was blocked.
        """
        ...
