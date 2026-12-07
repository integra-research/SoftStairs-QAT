# SoftStairs-QAT
SoftStairs quantization-aware training (QAT)

## Release to PyPI

Push an annotated tag matching the version in `pyproject.toml`, such as `v0.1.0`. GitHub Actions builds and checks the wheel and source distribution, tests the installed wheel, and saves both distributions as a workflow artifact.

For the first release, register a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) on PyPI with these settings.

| Setting | Value |
| --- | --- |
| PyPI project name | `softstairs-qat` |
| GitHub owner | `integra-research` |
| GitHub repository | `SoftStairs-QAT` |
| Workflow filename | `ci.yml` |
| Environment | `pypi` |

Restrict the GitHub `pypi` environment to version tags. When ready to publish to PyPI, publish a GitHub Release for the existing tag. GitHub Actions rebuilds and tests the distributions from that tag before uploading them to PyPI.
