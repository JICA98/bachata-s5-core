#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <span>

namespace Libs::Graphics::NativeProducerInputProof {
// Actual bytes transferred to the native owner, not a remembered guest value.
// Only the serial recorder may mutate or consult this table.
struct Mapping { uint64_t backing=0, virt=0; bool operator==(const Mapping&) const=default; };
struct Table {
    static constexpr size_t MaxWords=796, Capacity=16;
    struct Entry {
        uint64_t address=0,bytes=0;
        Mapping mapping{};
        const void* owner=nullptr;
        std::array<uint32_t,MaxWords> words{};
        std::bitset<MaxWords> valid{};
    };
    std::array<Entry,Capacity> entries{};
    std::array<std::pair<uint64_t,uint64_t>,Capacity> bounds{};
    uint64_t min_addr=UINT64_MAX,max_addr=0;
    size_t next=0;
    bool Active() const {return next!=0;}
    static bool Valid(uint64_t a,uint64_t n){return n&&!(a&3u)&&!(n&3u)&&n<=MaxWords*4&&n<=UINT64_MAX-a;}
    void RebuildBounds() {
        uint64_t lo=UINT64_MAX,hi=0;
        for(size_t i=0;i<Capacity;++i){
            const auto& e=entries[i];
            if(e.bytes){
                const uint64_t end=e.address+e.bytes;
                bounds[i]={e.address,end};
                if(e.address<lo)lo=e.address;
                if(end>hi)hi=end;
            } else {
                bounds[i]={0,0};
            }
        }
        min_addr=lo;max_addr=hi;
    }
    void Watch(uint64_t a,uint64_t n,Mapping mapping){
        if(!Valid(a,n)||!mapping.backing||!mapping.virt)return;
        for(auto& e:entries)if(e.address==a&&e.bytes==n){
            if(e.mapping!=mapping){e.valid.reset();e.owner=nullptr;e.mapping=mapping;}
            return;
        }
        const size_t idx=next++%Capacity;
        auto& e=entries[idx]; e={};e.address=a;e.bytes=n;e.mapping=mapping;
        RebuildBounds();
    }
    void Invalidate(uint64_t a,uint64_t n){
        if(!n||n>UINT64_MAX-a){
            for(auto& e:entries)if(e.bytes){e.valid.reset();e.owner=nullptr;}
            return;
        }
        if(a>=max_addr||a+n<=min_addr)return;
        const uint64_t end=a+n;
        for(size_t i=0;i<Capacity;++i){
            const auto [eb,ee]=bounds[i];
            if(!ee||a>=ee||eb>=end)continue;
            entries[i].valid.reset();entries[i].owner=nullptr;
        }
    }
    // Exact write intervals invalidate touched words, not their untouched
    // neighbors. Owner registration/reuse still calls the whole-entry path.
    void InvalidateWords(uint64_t a,uint64_t n){
        if(!n||n>UINT64_MAX-a){Invalidate(a,n);return;}
        if(a>=max_addr||a+n<=min_addr)return;
        const uint64_t end=a+n;
        for(size_t i=0;i<Capacity;++i){
            const auto [eb,ee]=bounds[i];
            if(!ee||a>=ee||eb>=end)continue;
            auto& e=entries[i];
            const auto first=(std::max(a,eb)-eb)/4;
            const auto stop=(std::min(end,ee)-eb+3)/4;
            for(size_t j=first;j<stop;++j)e.valid.reset(j);
            if(e.valid.none())e.owner=nullptr;
        }
    }
    void Upload(const void* owner,uint64_t a,std::span<const uint8_t> bytes){
        if(!owner||bytes.empty()||bytes.size()>UINT64_MAX-a)return;
        if(a>=max_addr||a+bytes.size()<=min_addr)return;
        const uint64_t end=a+bytes.size();
        for(size_t idx=0;idx<Capacity;++idx){
            const auto [eb,ee]=bounds[idx];
            if(!ee||a>=ee||eb>=end)continue;
            auto& e=entries[idx];
            if(e.owner!=owner){e.valid.reset();e.owner=owner;}
            const auto first=(std::max(a,eb)-eb)/4;
            const auto stop=(std::min(end,ee)-eb+3)/4;
            for(size_t i=first;i<stop;++i){
                const auto word=eb+i*4;
                if(word>=end||a>=word+4)continue;
                if(word<a||word+4>end){e.valid.reset(i);continue;}
                std::memcpy(&e.words[i],bytes.data()+word-a,4);e.valid.set(i);
            }
        }
    }
    bool Read(const void* owner,uint64_t a,Mapping mapping,std::span<uint32_t> output)const{
        if(!owner||!Valid(a,output.size_bytes())||!mapping.backing||!mapping.virt)return false;
        for(const auto& e:entries){
            if(e.owner!=owner||e.mapping!=mapping||a<e.address||output.size_bytes()>e.bytes||a-e.address>e.bytes-output.size_bytes())continue;
            const auto first=(a-e.address)/4;
            bool complete=true;for(size_t i=0;i<output.size();++i)complete&=e.valid[first+i];
            if(!complete)continue;
            std::copy_n(e.words.begin()+first,output.size(),output.begin());return true;
        }
        return false;
    }
};
}
