#include "gsp.h"
#include "tinynv.h"
#include "tinynv_pci.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static int g_closed;

static uint32_t fake_cfg_read(tinynv_pci_t *p, uint32_t off, uint32_t sz)
{
	(void)p;
	(void)off;
	(void)sz;
	return 0xffffffffu;
}

static uint32_t mock_bar_cfg_read(tinynv_pci_t *p, uint32_t off, uint32_t sz)
{
	const uint32_t *bars = (const uint32_t *)p->ctx;
	if (sz != 4 || off < 0x10u || off > 0x24u || ((off - 0x10u) & 3u) != 0)
		return 0xffffffffu;
	return bars[(off - 0x10u) / 4u];
}

static void fake_cfg_write(tinynv_pci_t *p, uint32_t off, uint32_t sz, uint32_t v)
{
	(void)p;
	(void)off;
	(void)sz;
	(void)v;
}

static int fake_bar_info(tinynv_pci_t *p, int bar, uint64_t *b, uint64_t *s)
{
	(void)p;
	(void)bar;
	(void)b;
	(void)s;
	return -1;
}

static int fake_bar_map(tinynv_pci_t *p, int bar, uint64_t off, uint64_t sz, tinynv_mmio_t *o)
{
	(void)p;
	(void)bar;
	(void)off;
	(void)sz;
	(void)o;
	return -1;
}

static void fake_bar_unmap(tinynv_pci_t *p, tinynv_mmio_t *m)
{
	(void)p;
	(void)m;
}

static int fake_dma_alloc(tinynv_pci_t *p, size_t sz, tinynv_dma_t *o)
{
	(void)p;
	(void)sz;
	(void)o;
	return -1;
}

static void fake_dma_free(tinynv_pci_t *p, tinynv_dma_t *d)
{
	(void)p;
	(void)d;
}

static void fake_close(tinynv_pci_t *p)
{
	(void)p;
	g_closed++;
}

int main(void)
{
	assert(tinynv_init_with_pci(NULL) == TINYNV_ERR_INVALID);

	tinynv_pci_t bad;
	memset(&bad, 0, sizeof(bad));
	assert(tinynv_init_with_pci(&bad) == TINYNV_ERR_INVALID);

	tinynv_pci_t ok = {
		.name = "mock",
		.live = 0,
		.cfg_read = fake_cfg_read,
		.cfg_write = fake_cfg_write,
		.bar_info = fake_bar_info,
		.bar_map = fake_bar_map,
		.bar_unmap = fake_bar_unmap,
		.dma_alloc = fake_dma_alloc,
		.dma_free = fake_dma_free,
		.close = fake_close,
	};
	assert(tinynv_init_with_pci(&ok) == TINYNV_OK);

	tinynv_device_t dev = NULL;
	assert(tinynv_device_get(&dev, 0) == TINYNV_OK && dev != NULL);

	/* Null-device event timing contract (recorded, reversed, unrecorded, DISABLE_TIMING). */
	tinynv_stream_t st = NULL;
	tinynv_event_t ev0 = NULL, ev1 = NULL, ev_notime = NULL, ev_unrec = NULL;
	assert(tinynv_stream_create(dev, &st) == TINYNV_OK && st != NULL);
	assert(tinynv_event_create(dev, &ev0) == TINYNV_OK);
	assert(tinynv_event_create_flags(dev, TINYNV_EVENT_DEFAULT, &ev1) == TINYNV_OK);
	assert(tinynv_event_create_flags(dev, TINYNV_EVENT_DISABLE_TIMING, &ev_notime) ==
	       TINYNV_OK);
	assert(tinynv_event_create(dev, &ev_unrec) == TINYNV_OK);
	assert(tinynv_event_record(ev0, st) == TINYNV_OK);
	assert(tinynv_event_record(ev1, st) == TINYNV_OK);
	assert(tinynv_event_record(ev_notime, st) == TINYNV_OK);

	int64_t ns_fwd = -1, ns_rev = 1;
	float ms_fwd = -1.0f;
	assert(tinynv_event_elapsed_ns(&ns_fwd, ev0, ev1) == TINYNV_OK && ns_fwd >= 0);
	assert(tinynv_event_elapsed_ns(&ns_rev, ev1, ev0) == TINYNV_OK && ns_rev == -ns_fwd);
	assert(tinynv_event_elapsed(&ms_fwd, ev0, ev1) == TINYNV_OK && ms_fwd >= 0.0f);
	assert(tinynv_event_elapsed_ns(&ns_fwd, ev_notime, ev1) == TINYNV_ERR_INVALID);
	assert(tinynv_event_elapsed_ns(&ns_fwd, ev0, ev_unrec) == TINYNV_ERR_INVALID);
	assert(tinynv_event_destroy(ev_unrec) == TINYNV_OK);
	assert(tinynv_event_destroy(ev_notime) == TINYNV_OK);
	assert(tinynv_event_destroy(ev1) == TINYNV_OK);
	assert(tinynv_event_destroy(ev0) == TINYNV_OK);
	assert(tinynv_stream_destroy(st) == TINYNV_OK);
	tinynv_shutdown();
	assert(g_closed == 1);
	tinynv_shutdown();
	assert(g_closed == 1);

	/* RMPcieLinkSpeed encoding contract (offline). */
	uint32_t v = 0;
	assert(tinynv_gsp_encode_pcie_link_speed(NULL, &v) == 0);
	assert(tinynv_gsp_encode_pcie_link_speed("off", &v) == 0);
	assert(tinynv_gsp_encode_pcie_link_speed("invalid", &v) == 0);
	assert(tinynv_gsp_encode_pcie_link_speed("lock", &v) == 1 && v == 0x80000000u);
	assert(tinynv_gsp_encode_pcie_link_speed("gen3", &v) == 1 && v == 0x800000a0u);
	assert(tinynv_gsp_encode_pcie_link_speed("gen4", &v) == 1 && v == 0x80000095u);
	assert(tinynv_gsp_encode_pcie_link_speed("gen4_unlocked", &v) == 1 && v == 0x00000095u);
	assert(tinynv_gsp_encode_pcie_link_speed("gen4_default", &v) == 1 && v == 0x80000080u);
	assert(tinynv_gsp_encode_pcie_link_speed("gen5", &v) == 1 && v == 0x80000055u);

	/* Open-time Gen4-hold policy contract (offline). */
	tinynv_pcie_policy_t pol;
	/* VBIOS-boot card already at Gen4 -> hold Gen4 with ASPM/ASLM/GenSwitch/HASD. */
	tinynv_gsp_select_pcie_link_policy(4, 0, 0, NULL, &pol);
	assert(pol.hold_gen4 == 1 && pol.send_rm_link_speed == 0);
	assert(pol.send_power_control == 1 && pol.power_control == 0x3u);
	assert(pol.send_aslm_cfg == 1 && pol.aslm_cfg == 0u);
	assert(pol.no_gen_switch == 1 && pol.set_hasd == 1);

	/* Auto retry fallback after failed Gen4-hold -> cap safely at Gen3. */
	tinynv_gsp_select_pcie_link_policy(4, 0, 1, "auto", &pol);
	assert(pol.hold_gen4 == 0 && pol.send_rm_link_speed == 1 &&
	       pol.rm_link_speed == 0x800000a0u);
	assert(pol.send_power_control == 1 && pol.power_control == 0x3u);
	assert(pol.send_aslm_cfg == 0 && pol.no_gen_switch == 0 && pol.set_hasd == 0);

	/* VBIOS-boot card opened below Gen4 (TB3/TB4 or downshifted Gen1) -> safe Gen3 cap. */
	tinynv_gsp_select_pcie_link_policy(3, 0, 0, NULL, &pol);
	assert(pol.hold_gen4 == 0 && pol.send_rm_link_speed == 1 &&
	       pol.rm_link_speed == 0x800000a0u);
	tinynv_gsp_select_pcie_link_policy(1, 0, 0, "auto", &pol);
	assert(pol.hold_gen4 == 0 && pol.send_rm_link_speed == 1 &&
	       pol.rm_link_speed == 0x800000a0u);

	/* Blackwell chain-of-trust (fmc_boot=1) leaves link policy untouched under auto. */
	tinynv_gsp_select_pcie_link_policy(4, 1, 0, NULL, &pol);
	assert(pol.hold_gen4 == 0 && pol.send_rm_link_speed == 0 && pol.send_power_control == 0 &&
	       pol.send_aslm_cfg == 0 && pol.no_gen_switch == 0 && pol.set_hasd == 0);

	/* Explicit overrides. */
	tinynv_gsp_select_pcie_link_policy(4, 0, 0, "gen3", &pol);
	assert(pol.hold_gen4 == 0 && pol.send_rm_link_speed == 1 &&
	       pol.rm_link_speed == 0x800000a0u && pol.set_hasd == 0);
	tinynv_gsp_select_pcie_link_policy(4, 0, 0, "off", &pol);
	assert(pol.hold_gen4 == 0 && pol.send_rm_link_speed == 0 && pol.send_power_control == 0);
	tinynv_gsp_select_pcie_link_policy(1, 0, 1, "gen4_hold", &pol);
	assert(pol.hold_gen4 == 1 && pol.send_rm_link_speed == 0 && pol.set_hasd == 1);

	/* PCI config BAR bus address decoder (32-bit, 64-bit, I/O, reserved, unreadable). */
	uint32_t mock_bars[6] = {
		0x01000000u, /* BAR0: 32-bit MMIO */
		0x4000000cu, /* BAR1: 64-bit prefetchable MMIO lo */
		0x00000002u, /* BAR1 hi -> 0x240000000 */
		0x5000000cu, /* BAR3: 64-bit prefetchable MMIO lo */
		0x00000000u, /* BAR3 hi -> 0x50000000 */
		0x0000e001u, /* BAR5: I/O BAR (rejected) */
	};
	tinynv_pci_t bar_pci = ok;
	bar_pci.ctx = mock_bars;
	bar_pci.cfg_read = mock_bar_cfg_read;
	assert(tinynv_pci_cfg_bar_bus_addr(NULL, 0) == 0);
	assert(tinynv_pci_cfg_bar_bus_addr(&ok, 0) == 0); /* 0xffffffff */
	assert(tinynv_pci_cfg_bar_bus_addr(&ok, -1) == 0);
	assert(tinynv_pci_cfg_bar_bus_addr(&ok, 6) == 0);
	assert(tinynv_pci_cfg_bar_bus_addr(&bar_pci, 0) == 0x01000000ull);
	assert(tinynv_pci_cfg_bar_bus_addr(&bar_pci, 1) == 0x240000000ull);
	assert(tinynv_pci_cfg_bar_bus_addr(&bar_pci, 3) == 0x50000000ull);
	assert(tinynv_pci_cfg_bar_bus_addr(&bar_pci, 5) == 0); /* I/O BAR */
	uint32_t edge_bars[6] = {0x40000006u, 0, 0, 0, 0, 0x4000000cu};
	bar_pci.ctx = edge_bars;
	assert(tinynv_pci_cfg_bar_bus_addr(&bar_pci, 0) == 0); /* reserved BAR type */
	assert(tinynv_pci_cfg_bar_bus_addr(&bar_pci, 5) == 0); /* 64-bit BAR5 cannot span BAR6 */

	puts("test_tinynv_init_pci: PASS");
	return 0;
}
