
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>


/*
 * -------- Single Producer Single Consumer Ring Buffer ---------
 *  CUPTI is the producer (writes records into slots)
 *  Our reader is the consumer (reads slots and extracts records)
 *
 *  Layout in memory
 *	[slot0][slot1][slot2]....[slotN-1] then wraps back to slot0
 *
 *	head = next slot to READ consumer moves this
 *	tail = next slots to WRITE producer moves this
*/

template <size_t SLOT_SIZE, size_t NUM_SLOTS>
class SPSCRingBuffer{
	public:

		// -- Each slot holds one CUPTI buffer ---
		struct Slots
		{
			uint8_t data[SLOT_SIZE];	// raw bytes CUPTI writes into
			size_t  valid_size;		// how many bytes CUPTI wrote
			bool 	in_use;			// true = CUPTI is writing/has written
		};

		// -- Consstructor: allocates all slots upfront ---
		SPSCRingBuffer(): head_(0), tail_(0)
		{
			// ONE allocation at startup - never again
			slots_ = static_cast<Slots*>(aligned_alloc(64, sizeof(Slots) * NUM_SLOTS));
			
			if(!slots_)
			{
				fprintf(stderr, "RingBuffer: Failed to allocate slotsn\n");
				exit(1);
			}
			
			// marked all slots as free
			memset(slots_, 0, sizeof(Slots) * NUM_SLOTS);
		}

		// -- Destructor --
		~SPSCRingBuffer()
		{
			free(slots_);
		}
		
		/*
		 * @brief: called by CUPTI (bufferRequested) 
		 * Returns pointer to next free slots data area
		 * If ring is full, returns nullptr
		 */ 
		 uint8_t* aquire_slot(size_t* size_out)
		{
			size_t tail = tail_.load(std::memory_order_relaxed);
			size_t next_tail = (tail + 1) % NUM_SLOTS;

			// check if ring is full
			if (next_tail == head_.load(std::memory_order_acquire))
			{
				fprintf(stderr, "RingBuffer: FULL - Dropping buffer. " "Consider increasing NUM_SLOTS.\n");
				*size_out = 0;
				return nullptr;
			}

			slots_[tail].in_use = true;
			slots_[tail].valid_size = 0;

			*size_out = SLOT_SIZE;
			return slots_[tail].data;
		}


		 /*
		  *@brief: called by CUPTI (bufferCompleted)
		  * Marks slot as ready to be read, advances tail
		  */ 

		 void release_slot(uint8_t* buffer, size_t valid_size)
		 {
		 	(void)buffer;

			size_t tail = tail_.load(std::memory_order_relaxed);
			slots_[tail].valid_size = valid_size;
			slots_[tail].in_use = false;

			// memory_order_release ensures slot data is visible
			// to the consumer before the tail increment
			tail_.store((tail + 1) % NUM_SLOTS, std::memory_order_release);
		 
		 }
	
		
		 /*
		  * @brief: Called by reader to check if 
		  * data is available 
		  */ 

		bool has_data() const
		{
			return head_.load(std::memory_order_acquire)
				!= tail_.load(std::memory_order_acquire);
		}

		/*
		 * @breif: called by reader to get next slot
		 */

		Slots* peek_head()
		{
			if(!has_data())
				return nullptr;
			size_t head = head_.load(std::memory_order_relaxed);
			return &slots_[head];
		}

		/*
		 * @brief: called after reader is done with the head slots 
		 */ 
		
		void consume_head()
		{
			size_t head = head_.load(std::memory_order_relaxed);
			slots_[head].in_use = false;
			slots_[head].valid_size = 0;
			head_.store((head + 1) % NUM_SLOTS, std::memory_order_release);
		}

		/*
		 * @brief: How many slots are currently filled
		 */

		size_t size() const
		{
			size_t h = head_.load(std::memory_order_acquire);
			size_t t = tail_.load(std::memory_order_acquire);
			return (t - h + NUM_SLOTS) % NUM_SLOTS;
		}

		static constexpr size_t slot_size()
		{
			return SLOT_SIZE;
		}

		static constexpr size_t num_slots()
		{
			return NUM_SLOTS;
		}

	private:
			
		Slots* slots_;
		alignas(64) std::atomic<size_t> head_;	// consumer pointer
		alignas(64) std::atomic<size_t> tail_;	// producer pointer
		// alignas(64) puts head_ and tail_ on seprate cache lines
		// prevents false sharing - CPU cahche thrashing between threads
};		
	

// ---- Our specific ring buffer type ------
// 8 slots X 2 MB each = 16MB total - allocated ones at startup
using CuptiRingBuffer = SPSCRingBuffer<2 * 1024 * 1024, 8>;


