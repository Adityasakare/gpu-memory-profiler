
import sys
sys.path.insert(0, '/workspace/build')
import gpuprofiler_ext

class ProfileSession:
    def __init__(self, label="default"):
        self.label = label;
        self.records = []


    def __enter__(self):
        gpuprofiler_ext.start(self.label)
        return self;

    def __exit__(self, *args):
        self.records = gpuprofiler_ext.stop()

    def print_summary(self):
        print(f"\n=== gpuprofiler session: {self.label} ===")
        print(f"Total records: {len(self.records)}")
        for r in self.records:
            print(" ", repr(r))

    
def profile(label="default"):
    return ProfileSession(label)

