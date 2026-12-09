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
        const request = indexedDB.open(this.dbName, 1);
        request.onupgradeneeded = () => {
          const db = request.result;
          if (!db.objectStoreNames.contains(this.storeName)) db.createObjectStore(this.storeName, {keyPath: "key"});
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
      if (!db) return null;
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
      await this.touchAndEvict(db, key);
      return bytes;
    }

    async touchAndEvict(db, key) {
      const entries = await new Promise((resolve, reject) => {
        const request = db.transaction(this.storeName, "readonly").objectStore(this.storeName).getAll();
        request.onsuccess = () => resolve(request.result || []);
        request.onerror = () => reject(request.error || new Error("Could not inspect range cache."));
      });
      const current = entries.find(entry => entry.key === key);
      if (current) current.lastUsed = Date.now();
      entries.sort((a, b) => (a.lastUsed || 0) - (b.lastUsed || 0));
      let total = entries.reduce((sum, entry) => sum + (entry.bytes ? entry.bytes.byteLength : 0), 0);
      const tx = db.transaction(this.storeName, "readwrite");
      const store = tx.objectStore(this.storeName);
      if (current) store.put(current);
      for (const entry of entries) {
        if (total <= this.persistentBudget) break;
        store.delete(entry.key);
        total -= entry.bytes ? entry.bytes.byteLength : 0;
      }
      await new Promise((resolve, reject) => {
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error || new Error("Could not evict old range blocks."));
        tx.onabort = () => reject(tx.error || new Error("Range cache eviction was cancelled."));
      });
    }

    async writePersistent(key, bytes, digest) {
      const db = await this.openDB();
      if (!db) return;
      await new Promise((resolve, reject) => {
        const tx = db.transaction(this.storeName, "readwrite");
        tx.objectStore(this.storeName).put({
          key, revision: this.revision, sha256: digest,
          bytes: bytes.slice().buffer, lastUsed: Date.now()
        });
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error || new Error("Could not cache range block."));
        tx.onabort = () => reject(tx.error || new Error("Range cache write was cancelled."));
      });
      await this.touchAndEvict(db, key);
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

    async streamSplit(split, onBlock, signal) {
      if (typeof onBlock !== "function") throw new Error("streamSplit requires an async block callback.");
      if (!this.index) await this.loadIndex(signal);
      if (split !== "train" && split !== "validation") throw new Error("Unknown dataset split.");
      const metadata = this.index[split];
      let blocks = 0, bytesRead = 0, records = 0;
      for (let shardIndex = 0; shardIndex < metadata.shards.length; shardIndex++) {
        const shard = metadata.shards[shardIndex];
        for (let blockIndex = 0; blockIndex < shard.ranges.length; blockIndex++) {
          if (signal && signal.aborted) throw signal.reason || new Error("Dataset streaming was cancelled.");
          const range = shard.ranges[blockIndex];
          const payload = await this.getBlock(split, shard.path, blockIndex, signal);
          const isLastBlockOfShard = blockIndex === shard.ranges.length - 1;
          const isFinalBlock = shardIndex === metadata.shards.length - 1 && isLastBlockOfShard;
          await onBlock({
            split, shardPath: shard.path, blockIndex, isLastBlockOfShard, isFinalBlock,
            start: range.start, end: range.end,
            recordCount: range.record_count, bytes: payload
          });
          blocks++;
          bytesRead += payload.byteLength;
          records += range.record_count;
        }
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
