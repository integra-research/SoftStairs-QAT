# SoftStairs-QAT
SoftStairs quantization-aware training (QAT)

## Release to PyPI

For the first release, register a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) on PyPI with these settings.

| Setting | Value |
| --- | --- |
| PyPI project name | `softstairs-qat` |
| GitHub owner | `integra-research` |
| GitHub repository | `SoftStairs-QAT` |
| Workflow filename | `ci.yml` |
| Environment | `pypi` |

Restrict the GitHub `pypi` environment to version tags. Push an annotated tag matching the version in `pyproject.toml`, such as `v0.1.0`. GitHub Actions builds and checks the wheel and source distribution, tests the installed wheel, then publishes those artifacts to PyPI.
