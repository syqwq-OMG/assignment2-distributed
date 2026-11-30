# GPU Topology Matrix (`nvidia-smi topo -m`)

| Device | GPU0 | GPU1 | GPU2 | GPU3 | GPU4 | GPU5 | GPU6 | GPU7 | NIC0 | NIC1 | NIC2 | NIC3 | NIC4 | NIC5 | CPU Affinity | NUMA Affinity | GPU NUMA ID |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GPU0** | X | NV12 | NV12 | NV12 | NV12 | NV12 | NV12 | NV12 | SYS | PXB | NODE | SYS | SYS | NODE | 0-31,64-95 | 0 | N/A |
| **GPU1** | NV12 | X | NV12 | NV12 | NV12 | NV12 | NV12 | NV12 | SYS | PXB | NODE | SYS | SYS | NODE | 0-31,64-95 | 0 | N/A |
| **GPU2** | NV12 | NV12 | X | NV12 | NV12 | NV12 | NV12 | NV12 | SYS | NODE | PXB | SYS | SYS | NODE | 0-31,64-95 | 0 | N/A |
| **GPU3** | NV12 | NV12 | NV12 | X | NV12 | NV12 | NV12 | NV12 | SYS | NODE | PXB | SYS | SYS | NODE | 0-31,64-95 | 0 | N/A |
| **GPU4** | NV12 | NV12 | NV12 | NV12 | X | NV12 | NV12 | NV12 | NODE | SYS | SYS | PXB | NODE | SYS | 32-63,96-127 | 1 | N/A |
| **GPU5** | NV12 | NV12 | NV12 | NV12 | NV12 | X | NV12 | NV12 | NODE | SYS | SYS | PXB | NODE | SYS | 32-63,96-127 | 1 | N/A |
| **GPU6** | NV12 | NV12 | NV12 | NV12 | NV12 | NV12 | X | NV12 | NODE | SYS | SYS | NODE | PXB | SYS | 32-63,96-127 | 1 | N/A |
| **GPU7** | NV12 | NV12 | NV12 | NV12 | NV12 | NV12 | NV12 | X | NODE | SYS | SYS | NODE | PXB | SYS | 32-63,96-127 | 1 | N/A |
| **NIC0** | SYS | SYS | SYS | SYS | NODE | NODE | NODE | NODE | X | SYS | SYS | NODE | NODE | SYS |  |  |  |
| **NIC1** | PXB | PXB | NODE | NODE | SYS | SYS | SYS | SYS | SYS | X | NODE | SYS | SYS | NODE |  |  |  |
| **NIC2** | NODE | NODE | PXB | PXB | SYS | SYS | SYS | SYS | SYS | NODE | X | SYS | SYS | NODE |  |  |  |
| **NIC3** | SYS | SYS | SYS | SYS | PXB | PXB | NODE | NODE | NODE | SYS | SYS | X | NODE | SYS |  |  |  |
| **NIC4** | SYS | SYS | SYS | SYS | NODE | NODE | PXB | PXB | NODE | SYS | SYS | NODE | X | SYS |  |  |  |
| **NIC5** | NODE | NODE | NODE | NODE | SYS | SYS | SYS | SYS | SYS | NODE | NODE | SYS | SYS | X |  |  |  |

## Legend

- **X**: Self
- **SYS**: Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
- **NODE**: Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
- **PHB**: Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
- **PXB**: Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
- **PIX**: Connection traversing at most a single PCIe bridge
- **NV#**: Connection traversing a bonded set of # NVLinks

## NIC Legend

- **NIC0**: `mlx5_0`
- **NIC1**: `mlx5_1`
- **NIC2**: `mlx5_2`
- **NIC3**: `mlx5_3`
- **NIC4**: `mlx5_4`
- **NIC5**: `mlx5_bond_0`