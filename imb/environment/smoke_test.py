"""Small executable sanity check for Stage 1."""

from .env import IMBEnv


def main() -> None:
    env = IMBEnv()
    env.reset(seed=7)
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step({"attacker": 2, "defender": 1})
        if any(terminated.values()) or any(truncated.values()):
            break
    print("Stage 1 smoke test passed")


if __name__ == "__main__":
    main()
