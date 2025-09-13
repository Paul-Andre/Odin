struct InternerShard {
  // TODO: fix the wastage of using StringMap<String>
  StringMap<String>  string_map;

  // Number of readers (all reading simultaneously)
  u32                num_readers = 0;
  BlockingMutex      num_readers_mutex;
  Condition          num_readers_zero;

  // Number of writers (the one currently writing + the ones queued)
  u32                num_writers = 0;
  BlockingMutex      num_writers_mutex;
  Condition          num_writers_zero;

  // Mutex for the one writer currently writing
  BlockingMutex      writing_mutex;
};

struct Interner {
  u32                   num_sharding_bits;
  Slice<InternerShard>  shards;
};

struct InternedString {
  // TODO: Should this type be the size of a single pointer?
  // Options:
  // - Make it a pointer to a permanently allocated String
  // - Make the string embed its length in memory in front of the data.
  // - Use a null-terminated string
  String string;
  bool operator==(const InternedString &other) const{
    return string.len == other.string.len && string.text == other.string.text;
  }
  bool operator!=(const InternedString &other) const{
    return !(*this == other);
  }
  operator String const &() const noexcept {
    return this->string;
  }
};

gb_internal InternedString interner_shard_intern(InternerShard *shard, StringHashKey const &key) {

  {
    mutex_lock(&shard->num_writers_mutex);
    defer (mutex_unlock(&shard->num_writers_mutex));

    while(shard->num_writers>0){
      condition_wait(&shard->num_writers_zero, &shard->num_writers_mutex);
    }

    {
      mutex_lock(&shard->num_readers_mutex);
      defer (mutex_unlock(&shard->num_readers_mutex));

      shard->num_readers += 1;
    }
  }

  InternedString ret = {};
  String *value = string_map_get(&shard->string_map, key);
  if (value) {
    ret.string = *value;
  }

  {
    mutex_lock(&shard->num_readers_mutex);
    defer (mutex_unlock(&shard->num_readers_mutex));

    shard->num_readers -= 1;
    if (shard->num_readers == 0) {
      condition_signal(&shard->num_readers_zero);
    }
  }

  if (value) {
    return ret;
  }

  {
    mutex_lock(&shard->num_writers_mutex);
    defer (mutex_unlock(&shard->num_writers_mutex));
    shard->num_writers+=1;
  }
  {
    mutex_lock(&shard->num_readers_mutex);
    defer (mutex_unlock(&shard->num_readers_mutex));

    while(shard->num_readers>0) {
      condition_wait(&shard->num_readers_zero, &shard->num_readers_mutex);
    }
  }
  {
    mutex_lock(&shard->writing_mutex);
    defer (mutex_unlock(&shard->writing_mutex));

    // Value might have been added by another writer while we were waiting, so need to recheck.
    // TODO: implement an efficient get_or_else_set or get_or_else_reserve operation in StringMap.
    value = string_map_get(&shard->string_map, key);
    if (value) {
      ret.string = *value;
    } else {
      string_map_set(&shard->string_map, key, key.string);
      ret.string = key.string;
    }
    condition_signal(&shard->num_readers_zero); // Signal for the next writer thread to wake up.
  }
  {
    mutex_lock(&shard->num_writers_mutex);
    defer (mutex_unlock(&shard->num_writers_mutex));
    shard->num_writers -= 1;
    if (shard->num_writers == 0) {
      condition_broadcast(&shard->num_writers_zero);
    }
  }
  return ret;

}

gb_internal InternedString interner_intern(Interner *interner, StringHashKey const &key) {
  u32 index = key.hash>>((sizeof(key.hash)*8) - interner->num_sharding_bits);
  return interner_shard_intern(&interner->shards[index], key);
}

gb_internal InternedString interner_intern(Interner *interner, String const &str) {
  // TODO: fnv64, the hash function currently used by StringMap and thus
  // string_hash_string, is NOT adequate for this purpose since the distribution
  // of the higher bits (used for sharding) is very uneven.
	StringHashKey key = string_hash_string(str);
  return interner_intern(interner, key);
}

gb_internal InternedString interner_intern(Interner *interner, char const *key) {
	String k = make_string_c(key);
  return interner_intern(interner, k);
}

gb_internal void interner_init(Interner *interner, u32 num_sharding_bits=12) {
  interner->num_sharding_bits = num_sharding_bits;
  slice_init(&interner->shards, heap_allocator(), 1<<num_sharding_bits);
}

