/* Byte-range corpus reader. Fetches only indexed record-aligned blocks and keeps a bounded cache. */
(function (root) {
  "use strict";

  const DEFAULT_MEMORY_BYTES = 1024 * 1024;
  const DEFAULT_PERSISTENT_BYTES = 8 * 1024 * 1024;

  function hex(buffer) {
    return Array.from(new Uint8Array(buffer), value => value.toString(16).padStart(2, "0")).join("");
  }

  async function sha256(bytes) {
    return hex(await crypto.subtle.digest("SHA-256", bytes));
  }

  class DatasetRangeLoader {
    constructor(options) {
      const config = options || {};
      if (!config.baseUrl || !config.indexUrl) throw new Error("DatasetRangeLoader requires baseUrl and indexUrl.");
      this.baseUrl = new URL(config.baseUrl);
      this.indexUrl = new URL(config.indexUrl, this.baseUrl);
      this.revision = String(config.revision || "");
      this.modelCompatibility = String(config.modelCompatibility || "");
      this.dbName = config.dbName || "sherlock-dataset-range-cache-v1";
      this.storeName = "blocks";
      this.memoryBudget = config.memoryBudgetBytes == null ? DEFAULT_MEMORY_BYTES :
        Math.max(0, Number(config.memoryBudgetBytes) || 0);
      this.persistentBudget = config.persistentBudgetBytes == null ? DEFAULT_PERSISTENT_BYTES :
        Math.max(0, Number(config.persistentBudgetBytes) || 0);
      this.maxConcurrentFetches = Math.max(1, Math.min(4,
        Math.floor(Number(config.maxConcurrentFetches) || 3)));
      this.maxInFlightBytes = config.maxInFlightBytes == null ? 192 * 1024 :
        Math.max(0, Number(config.maxInFlightBytes) || 0);
      this.memoryBytes = 0;
      this.memory = new Map();
      this.index = null;
      this.dbPromise = null;
    }

    async loadIndex(signal) {
      const response = await fetch(this.indexUrl, {signal, cache: "no-store"});
      if (!response.ok) throw new Error("Could not load range index (HTTP " + response.status + ").");
      const index = await response.json();
      if (index.schema !== "sherlock-conversation-byte-range-index" ||
          index.schema_version !== 2 || (this.revision && index.dataset_revision !== this.revision) ||
          (this.modelCompatibility && index.model_compatibility !== this.modelCompatibility) ||
          !index.train || !Array.isArray(index.train.shards) ||
          !index.validation || !Array.isArray(index.validation.shards)) {
        throw new Error("The dataset range index is incompatible with this corpus revision.");
      }
      this.index = index;
      return index;
    }

    async openDB() {
      if (!("indexedDB" in root)) return null;
      if (!this.dbPromise) this.dbPromise = new Promise((resolve, reject) => {
        const request = indexedDB.open(this.dbName, 2);
        request.onupgradeneeded = event => {
          const db = request.result;
          const tx = request.transaction;
          const store = db.objectStoreNames.contains(this.storeName)
            ? tx.objectStore(this.storeName)
            : db.createObjectStore(this.storeName, {keyPath: "key"});
          if (!store.indexNames.contains("lru"))
            store.createIndex("lru", ["lastUsed", "size"], {unique: false});
          // Upgrade older cache entries with the metadata needed for key-only LRU
          // eviction. This cursor processes one record at a time, not getAll().
          if (event.oldVersion < 2) {
            let totalBytes = 0;
            const cursorRequest = store.openCursor();
            cursorRequest.onsuccess = () => {
              const cursor = cursorRequest.result;
              if (!cursor) {
                store.put({key: "__cache_meta__", totalBytes});
                return;
              }
              const entry = cursor.value;
              if (entry.key !== "__cache_meta__") {
                entry.size = Number(entry.size) || (entry.bytes ? entry.bytes.byteLength : 0);
                entry.lastUsed = Number(entry.lastUsed) || 0;
                totalBytes += entry.size;
                cursor.update(entry);
              }
              cursor.continue();
            };
          }
        };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error || new Error("Could not open range cache."));
      });
      return this.dbPromise;
    }


    remember(key, bytes, digest) {
      if (this.memory.has(key)) {
        this.memoryBytes -= this.memory.get(key).bytes.byteLength;
        this.memory.delete(key);
      }
      if (bytes.byteLength > this.memoryBudget) return;
      const copy = bytes.slice();
      this.memory.set(key, {bytes: copy, digest});
      this.memoryBytes += copy.byteLength;
      while (this.memoryBytes > this.memoryBudget && this.memory.size) {
        const oldestKey = this.memory.keys().next().value;
        this.memoryBytes -= this.memory.get(oldestKey).bytes.byteLength;
        this.memory.delete(oldestKey);
      }
    }

    async readPersistent(key, expectedDigest, expectedLength) {
      const db = await this.openDB();
      if (!db || this.persistentBudget <= 0) return null;
      const entry = await new Promise((resolve, reject) => {
        const request = db.transaction(this.storeName, "readonly").objectStore(this.storeName).get(key);
        request.onsuccess = () => resolve(request.result || null);
        request.onerror = () => reject(request.error || new Error("Could not read cached range."));
      });
      if (!entry || !(entry.bytes instanceof ArrayBuffer) || entry.bytes.byteLength !== expectedLength ||
          entry.sha256 !== expectedDigest) return null;
      const bytes = new Uint8Array(entry.bytes);
      if (await sha256(bytes) !== expectedDigest) return null;
      this.remember(key, bytes, expectedDigest);
      await this.touchPersistent(db, key);
      return bytes;
    }

    async touchPersistent(db, key) {
      await new Promise((resolve, reject) => {
        const tx = db.transaction(this.storeName, "readwrite");
        const store = tx.objectStore(this.storeName);
        const request = store.get(key);
        request.onsuccess = () => {
          const entry = request.result;
          if (entry) {
            entry.lastUsed = Date.now();
            store.put(entry);
          }
        };
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error || new Error("Could not update cached range usage."));
        tx.onabort = () => reject(tx.error || new Error("Range cache usage update was cancelled."));
      });
    }

    async writePersistent(key, bytes, digest) {
      if (this.persistentBudget <= 0 || bytes.byteLength > this.persistentBudget) return;
      const db = await this.openDB();
      if (!db) return;
      await new Promise((resolve, reject) => {
        const tx = db.transaction(this.storeName, "readwrite");
        const store = tx.objectStore(this.storeName);
        const oldRequest = store.get(key);
        const metaRequest = store.get("__cache_meta__");
        let oldEntry, meta, ready = 0;
        const prepare = () => {
          ready++;
          if (ready !== 2) return;
          const oldSize = oldEntry ? (Number(oldEntry.size) || (oldEntry.bytes ? oldEntry.bytes.byteLength : 0)) : 0;
          let totalBytes = Math.max(0, (Number(meta && meta.totalBytes) || 0) - oldSize + bytes.byteLength);
          store.put({
            key, revision: this.revision, sha256: digest,
            size: bytes.byteLength, bytes: bytes.slice().buffer, lastUsed: Date.now()
          });
          if (totalBytes <= this.persistentBudget) {
            store.put({key: "__cache_meta__", totalBytes});
            return;
          }
          const cursorRequest = store.index("lru").openKeyCursor();
          cursorRequest.onsuccess = () => {
            const cursor = cursorRequest.result;
            if (!cursor || totalBytes <= this.persistentBudget) {
              store.put({key: "__cache_meta__", totalBytes});
              return;
            }
            // The compound index key carries size, so eviction reads only keys
            // and metadata; it never materializes every cached ArrayBuffer.
            if (cursor.primaryKey !== key) {
              const size = Array.isArray(cursor.key) ? Number(cursor.key[1]) || 0 : 0;
              store.delete(cursor.primaryKey);
              totalBytes = Math.max(0, totalBytes - size);
            }
            cursor.continue();
          };
          cursorRequest.onerror = () => tx.abort();
        };
        oldRequest.onsuccess = () => { oldEntry = oldRequest.result || null; prepare(); };
        metaRequest.onsuccess = () => { meta = metaRequest.result || null; prepare(); };
        oldRequest.onerror = () => tx.abort();
        metaRequest.onerror = () => tx.abort();
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error || new Error("Could not cache verified range."));
        tx.onabort = () => reject(tx.error || new Error("Range cache write was cancelled."));
      });
    }

    async getBlock(split, shardPath, blockIndex, signal) {
      if (!this.index) await this.loadIndex(signal);
      if (split !== "train" && split !== "validation") throw new Error("Unknown dataset split.");
      if (!/^(train|validation)-\d{4}\.txt$/.test(shardPath))
        throw new Error("The requested shard path is invalid.");
      const shard = this.index[split].shards.find(item => item.path === shardPath);
      const block = shard && shard.ranges[blockIndex];
      if (!shard || !block || !Number.isInteger(block.start) || !Number.isInteger(block.end) ||
          block.start < 0 || block.end <= block.start || block.end > shard.bytes ||
          !Number.isInteger(block.record_count) || block.record_count < 1 ||
          !/^[a-f0-9]{64}$/i.test(block.sha256 || "")) {
        throw new Error("The requested range block is missing or invalid.");
      }
      const expectedLength = block.end - block.start;
      const key = [this.revision || this.index.dataset_revision, split, shardPath, blockIndex].join(":");
      const inMemory = this.memory.get(key);
      if (inMemory && inMemory.bytes.byteLength === expectedLength && inMemory.digest === block.sha256) {
        this.memory.delete(key);
        this.memory.set(key, inMemory);
        return inMemory.bytes.slice();
      }
      const persisted = await this.readPersistent(key, block.sha256, expectedLength).catch(() => null);
      if (persisted) return persisted.slice();

      const url = new URL(shardPath, this.baseUrl);
      const response = await fetch(url, {
        signal, cache: "no-store",
        headers: {Range: "bytes=" + block.start + "-" + (block.end - 1)}
      });
      if (response.status !== 206) throw new Error("Range request for " + shardPath + " returned HTTP " + response.status + ", expected 206.");
      const contentRange = response.headers.get("Content-Range");
      const expectedRange = "bytes " + block.start + "-" + (block.end - 1) + "/" + shard.bytes;
      // Content-Range is not a CORS-safelisted response header. If Storage exposes
      // it, verify it; otherwise the 206 status, exact length and SHA-256 still
      // prove that this exact indexed block was returned.
      if (contentRange && contentRange !== expectedRange)
        throw new Error("Range response Content-Range did not match the requested block.");
      const bytes = new Uint8Array(await response.arrayBuffer());
      if (bytes.byteLength !== expectedLength) throw new Error("Range response length did not match the index.");
      if (await sha256(bytes) !== block.sha256.toLowerCase()) throw new Error("Range block SHA-256 verification failed.");
      this.remember(key, bytes, block.sha256);
      await this.writePersistent(key, bytes, block.sha256).catch(() => {});
      return bytes.slice();
    }

    async streamSplit(split, onBlock, signal, options = {}) {
      if (typeof onBlock !== "function") throw new Error("streamSplit requires an async block callback.");
      if (!this.index) await this.loadIndex(signal);
      if (split !== "train" && split !== "validation") throw new Error("Unknown dataset split.");
      const metadata = this.index[split];
      const orderedBlocks = [];
      let largestBlockBytes = 1;
      for (let shardIndex = 0; shardIndex < metadata.shards.length; shardIndex++) {
        const shard = metadata.shards[shardIndex];
        for (let blockIndex = 0; blockIndex < shard.ranges.length; blockIndex++) {
          const range = shard.ranges[blockIndex];
          largestBlockBytes = Math.max(largestBlockBytes, Number(range.end) - Number(range.start));
          orderedBlocks.push({
            shard, shardIndex, blockIndex, range,
            isLastBlockOfShard: blockIndex === shard.ranges.length - 1,
            isFinalBlock: shardIndex === metadata.shards.length - 1 && blockIndex === shard.ranges.length - 1
          });
        }
      }

      const requestedConcurrency = Math.max(1, Math.min(4,
        Math.floor(Number(options.concurrency) || this.maxConcurrentFetches)));
      const byteBudget = options.maxInFlightBytes == null
        ? this.maxInFlightBytes : Math.max(0, Number(options.maxInFlightBytes) || 0);
      const byteLimitedConcurrency = byteBudget > 0
        ? Math.max(1, Math.floor(byteBudget / largestBlockBytes)) : 1;
      const concurrency = Math.min(requestedConcurrency, byteLimitedConcurrency);
      const pending = new Map();
      let nextToSchedule = 0;
      const schedulePrefetch = () => {
        while (pending.size < concurrency && nextToSchedule < orderedBlocks.length) {
          const item = orderedBlocks[nextToSchedule];
          const order = nextToSchedule++;
          // Convert rejection into a value immediately so an out-of-order failed
          // fetch never becomes an unhandled promise while earlier blocks drain.
          const result = this.getBlock(split, item.shard.path, item.blockIndex, signal)
            .then(bytes => ({bytes}), error => ({error}));
          pending.set(order, result);
        }
      };

      let blocks = 0, bytesRead = 0, records = 0;
      schedulePrefetch();
      try {
        for (let order = 0; order < orderedBlocks.length; order++) {
          if (signal && signal.aborted)
            throw signal.reason || new Error("Dataset streaming was cancelled.");
          const item = orderedBlocks[order];
          const result = await pending.get(order);
          pending.delete(order);
          if (result.error) throw result.error;
          const payload = result.bytes;
          // A consumer may transfer payload.buffer to a worker, detaching this view.
          // Capture the byte count before invoking the callback so summary totals remain valid.
          const payloadLength = payload.byteLength;
          await onBlock({
            split, shardPath: item.shard.path, blockIndex: item.blockIndex,
            isLastBlockOfShard: item.isLastBlockOfShard, isFinalBlock: item.isFinalBlock,
            start: item.range.start, end: item.range.end,
            recordCount: item.range.record_count, bytes: payload
          });
          blocks++;
          bytesRead += payloadLength;
          records += item.range.record_count;
          // Refill only after the consumer has accepted the current block. The
          // callback's payload plus pending fetches therefore stay within the
          // configured in-flight window while network work overlaps worker ACKs.
          schedulePrefetch();
        }
      } catch (error) {
        // Pending promises already have rejection handlers; no detached work
        // can create unhandled rejections if the consumer aborts the stream.
        throw error;
      }
      return {split, blocks, bytesRead, records};
    }

    clearMemoryCache() {
      this.memory.clear();
      this.memoryBytes = 0;
    }
  }

  root.DatasetRangeLoader = DatasetRangeLoader;
})(typeof self !== "undefined" ? self : globalThis);
