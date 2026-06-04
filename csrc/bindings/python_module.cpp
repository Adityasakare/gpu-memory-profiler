
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cupti.h>
#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <cstdint>
#include "../cupti_core/RingBuffer.hpp"


namespace py = pybind11;

// -- Record: one GPU event (kernel or memcpy) ---
struct Record
{
	std::string kind;		// Kernel or memcpy
	std::string name;		// kernel name 
	uint64_t duration_us;		// duration in microseconds
	uint64_t bytes;			// bytes transferred (memcpy only)
	int grid_x;			// CUDA grid X (kernel only)
};

// --- Global state ----
static CuptiRingBuffer	g_ring;
static std::vector<Record> g_records;
static bool g_active = false;


// -- CUPTI callbacks ---
void CUPTIAPI bufferRequested(uint8_t **buffer,
			     size_t *size,
			     size_t *maxNumRecords)
{
	*buffer = g_ring.aquire_slot(size);
	*maxNumRecords = 0;

}

void CUPTIAPI bufferCompleted(CUcontext ctx,
			      uint32_t streamId,
			      uint8_t *buffer,
			      size_t size,
			      size_t validSize)
{
	(void)ctx;
	(void)streamId;
	(void)size;

	if(!g_active)
		return;

	g_ring.release_slot(buffer, validSize);

	while(g_ring.has_data())
	{
		CuptiRingBuffer::Slots* slot = g_ring.peek_head();

		if(!slot || slot->valid_size == 0)
			break;

		CUpti_Activity *record = NULL;

		while(true)
		{
			CUptiResult status = cuptiActivityGetNextRecord(
					slot->data, slot->valid_size, &record);

			if(status == CUPTI_SUCCESS)
			{
				fprintf(stderr, "DEBUG record->kind = %d\n", (int)record->kind);
				if(record->kind == CUPTI_ACTIVITY_KIND_KERNEL ||
				    record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
				{
					CUpti_ActivityKernel9 *k = 
						(CUpti_ActivityKernel9*)record;
					Record r;

					r.kind = "KERNEL";
					r.name = std::string(k->name);
					r.duration_us = (k->end - k->start) / 1000;
					r.bytes = 0;
					r.grid_x = k->gridX;
					g_records.push_back(r);
				}
				else if(record->kind == CUPTI_ACTIVITY_KIND_MEMCPY ||
						record->kind == 1)
				{
					CUpti_ActivityMemcpy4 *m =
                                                (CUpti_ActivityMemcpy4*)record;
					
					fprintf(stderr, "DEBUG MEMCPY4 bytes=%llu start=%llu end=%llu diff=%llu\n",
        					(unsigned long long)m->bytes,
        					(unsigned long long)m->start,
        					(unsigned long long)m->end,
						(unsigned long long)(m->end - m->start));
					//CUpti_ActivityMemcpy5 *m = 
					//	(CUpti_ActivityMemcpy5*)record;
					Record r;

					r.kind = "MEMCPY";
					r.name = "";
					r.duration_us = (m->end - m->start) / 1000;
					r.bytes = m->bytes;
					r.grid_x = 0;
					g_records.push_back(r);
				}
				 else if (record->kind == CUPTI_ACTIVITY_KIND_MEMORY2) 
				 {
                 		   	CUpti_ActivityMemory3 *m = (CUpti_ActivityMemory3*)record;
					 fprintf(stderr, "DEBUG MEMORY2 bytes=%llu\n",
        					(unsigned long long)m->bytes);
					 // newer CUDA versions use MEMORY2 instead of MEMCPY
                   			// CUpti_ActivityMemory3 *m = (CUpti_ActivityMemory3*)record;
                    			Record r;
                    			
					r.kind        = "MEMCPY";
                    			r.name        = "memory2";
                   	 		r.duration_us = 0;
                    			r.bytes       = m->bytes;
                    			r.grid_x      = 0;
                    			g_records.push_back(r);
                		}
			
			} else {
				break;
			}
		}
			g_ring.consume_head();
	}
}


// ==================== FUnctions exposed to python ===================

void start_profiling(const std::string& label)
{
	g_records.clear();
	g_active = true;
	cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted);
	cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);
	cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL); 
	cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
	cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY2);
	cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY2);
	cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
	py::print("gpuprofiler: started session ->", label);
}

std::vector<Record> stop_profiling()
{
	cuptiActivityFlushAll(0);
	cuptiActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL);
	cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY);
	cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMORY2);
	g_active = false;
	return g_records;
}




/*
 *===================== Pybind11 module defination ===================
 */

PYBIND11_MODULE(gpuprofiler_ext, m)
{
	m.doc() = "GPU memory profiler - CUPTI bindings";

	// expose the Records struct as a python class
	py::class_<Record>(m, "Record")
		.def_readonly("kind", &Record::kind)
		.def_readonly("name", &Record::name)
		.def_readonly("duration_us", &Record::duration_us)
		.def_readonly("bytes", &Record::bytes)
		.def_readonly("grid_x", &Record::grid_x)
		.def("__repr__", [](const Record& r) {
			if(r.kind == "KERNEL")
				return "[KERNEL] " + r.name + 
					"duration=" + std::to_string(r.duration_us) + "us";
			else
				return "[MEMCPY] " + std::to_string(r.bytes) + 
					" bytes duration=" + 
					std::to_string(r.duration_us) + "us";
		});


	m.def("start", &start_profiling, "Start profiling session",
			py::arg("label") = "default");
	m.def("stop", &stop_profiling, "Stop and return records");

}






















