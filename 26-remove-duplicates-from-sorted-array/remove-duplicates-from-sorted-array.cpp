class Solution {
public:
    int removeDuplicates(vector<int>& nums) {
        int curr = 0, n = nums.size();
        for (int i = 0; i < n; i++) {
            if (nums[i] != nums[curr]) {
                curr += 1;
                nums[curr] = nums[i];
            }
        }
        return curr + 1;
    }
};