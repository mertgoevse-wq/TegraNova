/* SPDX-License-Identifier: GPL-3.0-or-later */
.section .rodata
.balign 16
.global tn_probe_shader
.global tn_probe_shader_end
tn_probe_shader:
.incbin "gpu_probe.dksh"
tn_probe_shader_end:

.balign 16
.global tn_q8_matvec_shader
.global tn_q8_matvec_shader_end
tn_q8_matvec_shader:
.incbin "gpu_q8_matvec.dksh"
tn_q8_matvec_shader_end:
