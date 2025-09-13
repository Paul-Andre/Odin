// compile with `clang++ -g test_interner.cpp -pthread` or `clang++ -O3 test_interner.cpp -pthread`
#include "common.cpp"
#include "timings.cpp"
#include "interner.cpp"

gb_internal String create_random_string(int max_len, bool caps=false){
  int len = rand()%max_len + 1;

  u8 *text = gb_alloc_array(heap_allocator(), u8, len+1);

  for (int i = 0; i<len; i++) {
    text[i] = (caps?'A':'a')+(rand()%26);
  }
  text[len] = 0;
  return make_string(text, len);
}

ThreadPool thread_pool;
Interner interner;

Slice<String> in_strings;
Slice<InternedString> out_strings;

gb_internal void initialize_strings_for_interning(int num) {

  Slice<String> recurring;
  slice_init(&recurring, heap_allocator(), num/100);
  for (int i=0; i<recurring.count; i++) {
    recurring[i] = create_random_string(16, true);
  }

  slice_init(&in_strings, heap_allocator(), num);
  for (int i=0; i<num; i++) {
    int a = rand()%3;
    if (a == 0) {
      String picked = recurring[rand()%recurring.count];
      in_strings[i] = copy_string(heap_allocator(), picked);
    } else if (a == 1) {
      in_strings[i] = create_random_string(16, false);
    } else {
      in_strings[i] = create_random_string(2, false);
    }
  }

  slice_init(&out_strings, heap_allocator(), num);
  for (int i=0; i<num; i++) {
    out_strings[i] = {make_string(NULL, 0)};
  }
}

struct Range {
  u32 begin;
  u32 end;
  u32 task_id;
};

gb_internal WORKER_TASK_PROC(interning_proc) {
  Range *r = (Range *)data;
  gb_printf("Starting task %d, processing from %d to %d\n", r->task_id, r->begin, r->end);
  for (int i=r->begin; i<r->end; i++) {
    out_strings[i] = interner_intern(&interner, in_strings[i]);
  }
  gb_printf("Finished task %d\n", r->task_id);
  return 0;
}

int test_full() {
  int num_strings = 10*1000*1000;

	virtual_memory_init();
  int num_sharding_bits = 10;
  interner_init(&interner, num_sharding_bits);

  gb_printf("Starting to test interning.\n");

  gb_printf("Generating test data.\n");
  initialize_strings_for_interning(num_strings);

  u32 num_threads = 16;
  thread_pool_init(&thread_pool, num_threads, "ThreadPoolWorker");

  gb_printf("Interning...\n");
  u64 start_time = time_stamp_time_now();

  for (int i=0; i<num_threads; i++) {
	  Range *range = gb_alloc_item(heap_allocator(), Range);
    range->begin = i*num_strings/num_threads;
    range->end = (i+1)*num_strings/num_threads;
    range->task_id = i;
    thread_pool_add_task(&thread_pool, interning_proc, (void *)range);
  }
  thread_pool_wait(&thread_pool);

  u64 finish_time = time_stamp_time_now();
  f64 time_seconds = (cast(f64)(finish_time - start_time))/(1000.*1000.*1000.);
  gb_printf("Interned %d strings using %d threads and %d sharding bits in %fs.\n", num_strings, num_threads, num_sharding_bits, time_seconds);

  gb_printf("Validating\n");
  gb_printf("Checking that the interned versions are equal to the original...");
  fflush(stdout);
  for (int i=0; i<num_strings; i++) {
    GB_ASSERT(in_strings[i] == out_strings[i]);
  }
  gb_printf(" Done.\n");


  gb_printf("Checking that duplicates are properly de-duplicated...");
  fflush(stdout);

  StringMap<InternedString> m = {};
  string_map_init(&m);
  int num_tested_duplicate = 0;

  for (int i=0; i<num_strings; i++) {
    String s = in_strings[i];
    InternedString *r = NULL;
    r = string_map_get(&m, s);
    if (r) {
      GB_ASSERT(r->string == out_strings[i].string);
      GB_ASSERT(r->string.len == out_strings[i].string.len);
      GB_ASSERT(r->string.text == out_strings[i].string.text);
      num_tested_duplicate+=1;
    } else {
      string_map_set(&m, s, out_strings[i]);
    }
  }
  GB_ASSERT(num_tested_duplicate > 0);
  gb_printf(" Done.\n");
  gb_printf("%d duplicates checked.\n", num_tested_duplicate);

  return 0;
}

int main() {

  int ret;

  if((ret = test_full())){
    return ret;
  }

  return 0;
}
