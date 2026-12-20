class Solution {
    // nums = [2,11,7,15], target = 9
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        int n = nums.size();
        unordered_map<int, int> mp;

        for (int i = 0; i < n; i++) {
            int diff = target - nums[i]; // 9-2=7, 9-11 = -2, 9-7=2

            if (mp.contains(diff)) { // mp.contain(2)
                return {mp[diff], i}; // Return both indices // {mp[2]=0, i=2} -> {0,2} -> Return {0,2}
            }

            mp[nums[i]] = i; // {2:0}, {11:1}
        }

        return {};
    }
};