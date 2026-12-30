class Retention:
    def __init__(self, owners):
        self.owners=tuple(owners);self.entries={}
    def recall(self, binding):
        if not binding.grant or binding.mode=="stock" or not binding.profile.known[6]:
            return False
        key=(binding.profile.source_pin,binding.profile.model_pin)
        row=self.entries.get(key)
        if row is None or len(self.owners)!=len(binding.owners) or any(a is not b for a,b in zip(self.owners,binding.owners)):
            return False
        binding.trace.update({i:min(.5,v) for i,v in row.items()})
        return True
    def commit(self, binding, query_trace):
        if (not binding.grant or not binding.profile.known[6] or not any(query_trace.values())
                or len(self.owners)!=len(binding.owners) or any(a is not b for a,b in zip(self.owners,binding.owners))):
            return False
        key=(binding.profile.source_pin,binding.profile.model_pin)
        if key not in self.entries and len(self.entries)>=32:return False
        self.entries[key]={i:float(v) for i,v in query_trace.items()}
        return True
