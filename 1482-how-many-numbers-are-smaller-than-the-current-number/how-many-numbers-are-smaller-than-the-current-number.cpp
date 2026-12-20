class Solution {
public:
    vector<int> smallerNumbersThanCurrent(vector<int>& nums) {
        vector<int> temp(nums);
        sort(temp.begin(), temp.end());

        unordered_map<int, int> mp;
        for (int i = 0; i < temp.size(); i++) {
            if (!mp.contains(temp[i])) {
                mp[temp[i]] = i;
            }
        }

        vector<int> ans;
        for (int i = 0; i < nums.size(); i++) {
            ans.push_back(mp[nums[i]]);
        }

        return ans;
    }
};