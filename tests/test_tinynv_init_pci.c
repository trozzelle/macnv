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
		.name      = "mock",
		.live      = 0,
		.cfg_read  = fake_cfg_read,
		.cfg_write = fake_cfg_write,
		.bar_info  = fake_bar_info,
		.bar_map   = fake_bar_map,
		.bar_unmap = fake_bar_unmap,
		.dma_alloc = fake_dma_alloc,
		.dma_free  = fake_dma_free,
		.close     = fake_close,
	};
	assert(tinynv_init_with_pci(&ok) == TINYNV_OK);

	tinynv_device_t dev = NULL;
	assert(tinynv_device_get(&dev, 0) == TINYNV_OK && dev != NULL);

	tinynv_shutdown();
	assert(g_closed == 1);
	tinynv_shutdown();
	assert(g_closed == 1);

	puts("test_tinynv_init_pci: PASS");
	return 0;
}
